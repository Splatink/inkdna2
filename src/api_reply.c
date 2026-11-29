#include "api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct ApiReply {
    const ApiRequest *request;
    Api api;
    char id[48];
    int64_t created;
    GString *events, *text, *thinking;
    Json *blocks, *calls;
    int tool_count, block_index, sequence, reasoning_tokens;
    bool text_open;
};

static void string(Json *obj, const char *key, const char *value) {
    json_object_object_add(obj, key, value ? json_object_new_string(value) : nullptr);
}

static void text(Json *obj, const char *key, Text value) {
    json_object_object_add(obj, key, json_object_new_string_len(value.data, value.size));
}

static void number(Json *obj, const char *key, int64_t value) {
    json_object_object_add(obj, key, json_object_new_int64(value));
}

static Json *typed(const char *type) {
    Json *obj = json_object_new_object();
    string(obj, "type", type);
    return obj;
}

static Json *only(Json *item) {
    Json *array = json_object_new_array();
    json_object_array_add(array, item);
    return array;
}

static Json *usage(const ApiReply *reply, int output) {
    int input = reply->request->tokens.count;
    Json *usage = json_object_new_object();
    if (reply->api == API_MESSAGES) {
        number(usage, "input_tokens", input);
        number(usage, "output_tokens", output);
    } else if (reply->api == API_RESPONSES) {
        number(usage, "input_tokens", input);
        number(usage, "output_tokens", output);
        number(usage, "total_tokens", input + output);
        Json *input_details = json_object_new_object(), *output_details = json_object_new_object();
        number(input_details, "cached_tokens", 0);
        number(output_details, "reasoning_tokens", reply->reasoning_tokens);
        json_object_object_add(usage, "input_tokens_details", input_details);
        json_object_object_add(usage, "output_tokens_details", output_details);
    } else {
        number(usage, "prompt_tokens", input);
        number(usage, "completion_tokens", output);
        number(usage, "total_tokens", input + output);
    }
    return usage;
}

Json *api_error(Api api, int status, const char *message) {
    const char *type;
    switch (status) {
    case 401:
        type = "authentication_error";
        break;
    case 404:
        type = api == API_MESSAGES ? "not_found_error" : "invalid_request_error";
        break;
    case 413:
        type = api == API_MESSAGES ? "request_too_large" : "invalid_request_error";
        break;
    case 503:
        type = api == API_MESSAGES ? "overloaded_error" : "server_error";
        break;
    default:
        type = status >= 500 ? (api == API_MESSAGES ? "api_error" : "server_error")
                             : "invalid_request_error";
        break;
    }
    Json *result = api == API_MESSAGES ? typed("error") : json_object_new_object();
    Json *error = typed(type);
    string(error, "message", message);
    json_object_object_add(result, "error", error);
    return result;
}

ApiReply *api_reply_open(Api api, const ApiRequest *request, uint64_t id) {
    ApiReply *reply = allocate(1, sizeof *reply);
    reply->api = api;
    reply->request = request;
    reply->created = time(nullptr);
    snprintf(reply->id, sizeof reply->id, "%s%016llx",
             api == API_CHAT ? "chatcmpl-" : api == API_MESSAGES ? "msg_" : "resp_",
             (unsigned long long)id);
    reply->events = g_string_new(nullptr);
    reply->text = g_string_new(nullptr);
    reply->thinking = g_string_new(nullptr);
    reply->blocks = json_object_new_array();
    reply->calls = json_object_new_array();
    return reply;
}

void api_reply_close(ApiReply *reply) {
    g_string_free(reply->events, true);
    g_string_free(reply->text, true);
    g_string_free(reply->thinking, true);
    json_object_put(reply->blocks);
    json_object_put(reply->calls);
    free(reply);
}

void api_reply_reasoning_token(ApiReply *reply) {
    ++reply->reasoning_tokens;
}

GString *api_reply_events(ApiReply *reply) {
    return reply->events;
}

static void event(ApiReply *reply, const char *name, Json *obj) {
    if (name)
        g_string_append_printf(reply->events, "event: %s\n", name);
    g_string_append_printf(reply->events, "data: %s\n\n", api_json(obj));
    json_object_put(obj);
}

static Json *base(ApiReply *reply) {
    Json *obj = json_object_new_object();
    string(obj, "id", reply->id);
    string(obj, "model", INK_API_MODEL);
    if (reply->api == API_CHAT) {
        string(obj, "object", reply->request->stream ? "chat.completion.chunk" : "chat.completion");
        number(obj, "created", reply->created);
    } else {
        string(obj, "type", "message");
        string(obj, "role", "assistant");
    }
    return obj;
}

static Json *choice(const char *key, Json *value, const char *finish) {
    Json *obj = json_object_new_object();
    number(obj, "index", 0);
    json_object_object_add(obj, key, value);
    string(obj, "finish_reason", finish);
    return obj;
}

static void chat_event(ApiReply *reply, Json *delta, const char *finish, Json *usage) {
    Json *chunk = base(reply);
    json_object_object_add(chunk, "choices", delta ? only(choice("delta", delta, finish))
                                                   : json_object_new_array());
    if (reply->request->include_usage)
        json_object_object_add(chunk, "usage", usage);
    event(reply, nullptr, chunk);
}

static Json *message(ApiReply *reply, Json *content, const char *stop_reason, const char *stop,
                     int output_tokens) {
    Json *obj = base(reply);
    json_object_object_add(obj, "content", content);
    string(obj, "stop_reason", stop_reason);
    string(obj, "stop_sequence", stop);
    json_object_object_add(obj, "usage", usage(reply, output_tokens));
    return obj;
}

static Json *response(ApiReply *reply, const char *status, int output_tokens) {
    Json *obj = json_object_new_object();
    string(obj, "id", reply->id);
    string(obj, "object", "response");
    number(obj, "created_at", reply->created);
    string(obj, "model", INK_API_MODEL);
    string(obj, "status", status);
    json_object_object_add(obj, "error", nullptr);
    Json *details = nullptr;
    if (!strcmp(status, "incomplete")) {
        details = json_object_new_object();
        string(details, "reason", "max_output_tokens");
    }
    json_object_object_add(obj, "incomplete_details", details);
    json_object_object_add(obj, "output", json_object_get(reply->blocks));
    json_object_object_add(obj, "usage", output_tokens < 0 ? nullptr : usage(reply, output_tokens));
    json_object_object_add(obj, "store", json_object_new_boolean(false));
    return obj;
}

static void response_event(ApiReply *reply, Json *obj) {
    number(obj, "sequence_number", reply->sequence++);
    event(reply, api_string(api_field(obj, "type")), obj);
}

static void response_status(ApiReply *reply, const char *event_type, const char *status, int tokens) {
    Json *obj = typed(event_type);
    json_object_object_add(obj, "response", response(reply, status, tokens));
    response_event(reply, obj);
}

static void response_item_event(ApiReply *reply, const char *type, Json *item) {
    Json *obj = typed(type);
    number(obj, "output_index", reply->block_index);
    json_object_object_add(obj, "item", item);
    response_event(reply, obj);
}

static Json *response_position(ApiReply *reply, const char *type, const char *id, bool content) {
    Json *obj = typed(type);
    string(obj, "item_id", id);
    number(obj, "output_index", reply->block_index);
    if (content)
        number(obj, "content_index", 0);
    return obj;
}

static void response_part_event(ApiReply *reply, const char *type, const char *id, Json *part) {
    Json *obj = response_position(reply, type, id, true);
    json_object_object_add(obj, "part", part);
    response_event(reply, obj);
}

static Json *response_text(Text value) {
    Json *part = typed("output_text");
    text(part, "text", value);
    json_object_object_add(part, "annotations", json_object_new_array());
    return part;
}

static Json *response_message(const char *id, const char *status, Json *content) {
    Json *item = typed("message");
    string(item, "id", id);
    string(item, "status", status);
    string(item, "role", "assistant");
    json_object_object_add(item, "content", content);
    return item;
}

static void response_text_id(const ApiReply *reply, char *id, size_t size) {
    snprintf(id, size, "msg_%s_%d", reply->id, reply->block_index);
}

static void response_text_delta(ApiReply *reply, Text value) {
    if (reply->request->stream) {
        char id[72];
        response_text_id(reply, id, sizeof id);
        if (!reply->text_open) {
            response_item_event(reply, "response.output_item.added",
                                response_message(id, "in_progress", json_object_new_array()));
            response_part_event(reply, "response.content_part.added", id,
                                response_text((Text){"", 0}));
        }
        Json *delta = response_position(reply, "response.output_text.delta", id, true);
        text(delta, "delta", value);
        json_object_object_add(delta, "logprobs", json_object_new_array());
        response_event(reply, delta);
    }
    g_string_append_len(reply->text, value.data, value.size);
    reply->text_open = true;
}

static void response_end_text(ApiReply *reply, bool length) {
    if (!reply->text_open)
        return;
    char id[72];
    response_text_id(reply, id, sizeof id);
    Text value = {reply->text->str, reply->text->len};
    Json *part = response_text(value);
    Json *item = response_message(id, length ? "incomplete" : "completed", only(part));
    if (reply->request->stream) {
        Json *done = response_position(reply, "response.output_text.done", id, true);
        text(done, "text", value);
        json_object_object_add(done, "logprobs", json_object_new_array());
        response_event(reply, done);
        response_part_event(reply, "response.content_part.done", id, json_object_get(part));
        response_item_event(reply, "response.output_item.done", json_object_get(item));
    }
    json_object_array_add(reply->blocks, item);
    ++reply->block_index;
    g_string_truncate(reply->text, 0);
    reply->text_open = false;
}

static Json *response_tool(const char *id, const char *call_id, const char *name, const char *args,
                           const char *status) {
    Json *item = typed("function_call");
    string(item, "id", id);
    string(item, "call_id", call_id);
    string(item, "name", name);
    string(item, "arguments", args);
    string(item, "status", status);
    return item;
}

static void response_tool_output(ApiReply *reply, const char *call_id, const char *name, const char *args) {
    response_end_text(reply, false);
    char id[72];
    snprintf(id, sizeof id, "fc_%s_%d", reply->id, reply->block_index);
    Json *item = response_tool(id, call_id, name, args, "completed");
    if (reply->request->stream) {
        response_item_event(reply, "response.output_item.added",
                            response_tool(id, call_id, name, "", "in_progress"));
        Json *delta = response_position(reply, "response.function_call_arguments.delta", id, false);
        string(delta, "delta", args);
        response_event(reply, delta);
        Json *done = response_position(reply, "response.function_call_arguments.done", id, false);
        string(done, "arguments", args);
        string(done, "name", name);
        response_event(reply, done);
        response_item_event(reply, "response.output_item.done", json_object_get(item));
    }
    json_object_array_add(reply->blocks, item);
    ++reply->block_index;
}

void api_reply_start(ApiReply *reply) {
    if (!reply->request->stream)
        return;
    if (reply->api == API_CHAT) {
        Json *delta = json_object_new_object();
        string(delta, "role", "assistant");
        chat_event(reply, delta, nullptr, nullptr);
    } else if (reply->api == API_RESPONSES) {
        response_status(reply, "response.created", "in_progress", -1);
        response_status(reply, "response.in_progress", "in_progress", -1);
    } else {
        Json *start = typed("message_start");
        json_object_object_add(start, "message", message(reply, json_object_new_array(), nullptr, nullptr, 0));
        event(reply, "message_start", start);
    }
}

void api_reply_heartbeat(ApiReply *reply) {
    if (reply->api == API_MESSAGES)
        event(reply, "ping", typed("ping"));
    else
        g_string_append(reply->events, ": ping\n\n");
}

static void block_event(ApiReply *reply, const char *type, const char *key, Json *value) {
    Json *obj = typed(type);
    number(obj, "index", reply->block_index);
    if (key)
        json_object_object_add(obj, key, value);
    event(reply, type, obj);
}

static void end_text(ApiReply *reply) {
    if (!reply->text_open)
        return;
    if (reply->request->stream) {
        block_event(reply, "content_block_stop", nullptr, nullptr);
        ++reply->block_index;
    } else {
        Json *obj = typed("text");
        text(obj, "text", (Text){reply->text->str, reply->text->len});
        json_object_array_add(reply->blocks, obj);
        g_string_truncate(reply->text, 0);
    }
    reply->text_open = false;
}

void api_reply_output(ApiReply *reply, Output kind, Text value) {
    if (!value.size)
        return;
    if (reply->api == API_CHAT) {
        if (reply->request->stream) {
            Json *delta = json_object_new_object();
            text(delta, kind == OUTPUT_TEXT ? "content" : "reasoning_content", value);
            chat_event(reply, delta, nullptr, nullptr);
        } else {
            GString *buffer = kind == OUTPUT_TEXT ? reply->text : reply->thinking;
            g_string_append_len(buffer, value.data, value.size);
        }
    } else if (reply->api == API_RESPONSES) {
        if (kind == OUTPUT_TEXT)
            response_text_delta(reply, value);
    } else if (kind == OUTPUT_TEXT) {
        if (reply->request->stream) {
            if (!reply->text_open) {
                Json *block = typed("text");
                string(block, "text", "");
                block_event(reply, "content_block_start", "content_block", block);
            }
            Json *delta = typed("text_delta");
            text(delta, "text", value);
            block_event(reply, "content_block_delta", "delta", delta);
        } else {
            g_string_append_len(reply->text, value.data, value.size);
        }
        reply->text_open = true;
    }
}

bool api_reply_tool(ApiReply *reply, Text value) {
    Json *call = api_parse(value.data, value.size);
    const char *name = api_string(api_field(call, "name"));
    Json *args = api_field(call, "args");
    if (!name || !api_has_tool(reply->request->tools, name) || !api_is(args, json_type_object)) {
        json_object_put(call);
        return false;
    }
    if (reply->tool_count && !reply->request->parallel_tools) {
        json_object_put(call);
        return true;
    }
    char id[72];
    snprintf(id, sizeof id, "%s_%s_%d", reply->api == API_MESSAGES ? "toolu" : "call", reply->id,
             reply->tool_count);
    if (reply->api == API_CHAT) {
        Json *tool = typed("function"), *function = json_object_new_object();
        string(tool, "id", id);
        string(function, "name", name);
        string(function, "arguments", api_json(args));
        json_object_object_add(tool, "function", function);
        if (reply->request->stream) {
            number(tool, "index", reply->tool_count);
            Json *delta = json_object_new_object();
            json_object_object_add(delta, "tool_calls", only(tool));
            chat_event(reply, delta, nullptr, nullptr);
        } else {
            json_object_array_add(reply->calls, tool);
        }
    } else if (reply->api == API_RESPONSES) {
        response_tool_output(reply, id, name, api_json(args));
    } else {
        end_text(reply);
        Json *tool = typed("tool_use");
        string(tool, "id", id);
        string(tool, "name", name);
        if (reply->request->stream) {
            json_object_object_add(tool, "input", json_object_new_object());
            block_event(reply, "content_block_start", "content_block", tool);
            Json *delta = typed("input_json_delta");
            string(delta, "partial_json", api_json(args));
            block_event(reply, "content_block_delta", "delta", delta);
            block_event(reply, "content_block_stop", nullptr, nullptr);
            ++reply->block_index;
        } else {
            json_object_object_add(tool, "input", json_object_get(args));
            json_object_array_add(reply->blocks, tool);
        }
    }
    ++reply->tool_count;
    json_object_put(call);
    return true;
}

void api_reply_error(ApiReply *reply, const char *error) {
    if (reply->api == API_RESPONSES) {
        Json *obj = typed("error");
        string(obj, "message", error);
        string(obj, "code", "server_error");
        response_event(reply, obj);
        return;
    }
    event(reply, reply->api == API_MESSAGES ? "error" : nullptr, api_error(reply->api, 500, error));
    if (reply->api == API_CHAT)
        g_string_append(reply->events, "data: [DONE]\n\n");
}

Json *api_reply_finish(ApiReply *reply, int output_tokens, bool length, const char *stop) {
    bool stream = reply->request->stream;
    if (reply->api == API_RESPONSES) {
        response_end_text(reply, length);
        const char *status = length ? "incomplete" : "completed";
        if (stream) {
            response_status(reply, length ? "response.incomplete" : "response.completed", status, output_tokens);
            return nullptr;
        }
        return response(reply, status, output_tokens);
    }
    if (reply->api == API_CHAT) {
        const char *reason = reply->tool_count ? "tool_calls" : length ? "length" : "stop";
        Json *counts = usage(reply, output_tokens);
        Json *data = json_object_new_object();
        if (stream) {
            chat_event(reply, data, reason, nullptr);
            if (reply->request->include_usage)
                chat_event(reply, nullptr, nullptr, counts);
            else
                json_object_put(counts);
            g_string_append(reply->events, "data: [DONE]\n\n");
            return nullptr;
        }
        string(data, "role", "assistant");
        if (reply->text->len || !reply->tool_count)
            text(data, "content", (Text){reply->text->str, reply->text->len});
        else
            string(data, "content", nullptr);
        if (reply->thinking->len)
            text(data, "reasoning_content", (Text){reply->thinking->str, reply->thinking->len});
        if (reply->tool_count)
            json_object_object_add(data, "tool_calls", json_object_get(reply->calls));
        Json *obj = base(reply);
        json_object_object_add(obj, "choices", only(choice("message", data, reason)));
        json_object_object_add(obj, "usage", counts);
        return obj;
    }

    end_text(reply);
    const char *reason = reply->tool_count ? "tool_use" : stop ? "stop_sequence" :
                         length ? "max_tokens" : "end_turn";
    if (!stream)
        return message(reply, json_object_get(reply->blocks), reason, stop, output_tokens);
    Json *obj = typed("message_delta"), *delta = json_object_new_object();
    string(delta, "stop_reason", reason);
    string(delta, "stop_sequence", stop);
    json_object_object_add(obj, "delta", delta);
    Json *usage = json_object_new_object();
    number(usage, "output_tokens", output_tokens);
    json_object_object_add(obj, "usage", usage);
    event(reply, "message_delta", obj);
    event(reply, "message_stop", typed("message_stop"));
    return nullptr;
}
