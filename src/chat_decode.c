#include "chat_decode.h"

#include <string.h>

static void emit_utf8(ChatDecode *d, ApiReply *reply, size_t limit, bool final) {
    GString *utf8 = g_string_sized_new(limit);
    const char *bytes = d->pending->str;
    size_t pos = 0;
    while (pos < limit) {
        gunichar ch = bytes[pos] ? g_utf8_get_char_validated(bytes + pos, limit - pos) : (gunichar)-1;
        if (ch == (gunichar)-2 && !final)
            break;
        if (ch == (gunichar)-1 || ch == (gunichar)-2) {
            g_string_append_unichar(utf8, 0xfffd);
            ++pos;
        } else {
            const char *next = g_utf8_next_char(bytes + pos);
            g_string_append_len(utf8, bytes + pos, next - (bytes + pos));
            pos = next - bytes;
        }
    }
    api_reply_output(reply, d->state == DECODE_THINKING ? OUTPUT_THINKING : OUTPUT_TEXT,
                     (Text){utf8->str, utf8->len});
    g_string_free(utf8, true);
    g_string_erase(d->pending, 0, pos);
}

static void consume_text(ChatDecode *d, ApiReply *reply, const ApiRequest *request) {
    size_t limit = d->pending->len, prefix = 0;
    for (size_t i = 0; request->stops && i < json_object_array_length(request->stops); ++i) {
        const char *stop = api_string(json_object_array_get_idx(request->stops, i));
        size_t size = strlen(stop);
        const char *match = memmem(d->pending->str, d->pending->len, stop, size);
        if (match && (!d->stop || (size_t)(match - d->pending->str) < limit)) {
            limit = match - d->pending->str;
            d->stop = stop;
        }
        size_t tail = MIN(size - 1, d->pending->len);
        for (; tail > prefix; --tail) {
            if (!memcmp(d->pending->str + d->pending->len - tail, stop, tail)) {
                prefix = tail;
                break;
            }
        }
    }
    if (d->stop) {
        emit_utf8(d, reply, limit, true);
        g_string_truncate(d->pending, 0);
    } else {
        emit_utf8(d, reply, limit - prefix, false);
    }
}

static bool end_block(ChatDecode *d, ApiReply *reply, bool length) {
    bool ok = true;
    if (d->state == DECODE_TOOL) {
        if (!length)
            ok = api_reply_tool(reply, (Text){d->pending->str, d->pending->len});
    } else if (d->state == DECODE_TEXT || d->state == DECODE_THINKING) {
        emit_utf8(d, reply, d->pending->len, true);
    }
    g_string_truncate(d->pending, 0);
    return ok;
}

bool chat_decode_finish(ChatDecode *d, ApiReply *reply, bool length) {
    return end_block(d, reply, length);
}

bool chat_decode_token(ChatDecode *d, const Tokenizer *t, ApiReply *reply,
                       const ApiRequest *request, int token) {
    Text bytes = tokenizer_piece(t, token, false);
    if (bytes.data) {
        if (d->state == DECODE_HEADER || d->state == DECODE_BETWEEN)
            return true;
        g_string_append_len(d->pending, bytes.data, bytes.size);
        if (d->state == DECODE_TEXT)
            consume_text(d, reply, request);
        else if (d->state == DECODE_THINKING) {
            api_reply_reasoning_token(reply);
            emit_utf8(d, reply, d->pending->len, false);
        }
        return true;
    }
    Text control = tokenizer_piece(t, token, true);
    int state;
    if (text_equal(control, "<|message_model|>"))
        state = DECODE_HEADER;
    else if (text_equal(control, "<|content_text|>"))
        state = DECODE_TEXT;
    else if (text_equal(control, "<|content_thinking|>"))
        state = DECODE_THINKING;
    else if (text_equal(control, "<|content_invoke_tool_json|>"))
        state = DECODE_TOOL;
    else if (text_equal(control, "<|end_message|>"))
        state = DECODE_BETWEEN;
    else
        return true;
    if (!end_block(d, reply, false))
        return false;
    d->state = state;
    return true;
}
