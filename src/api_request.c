#include "api.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static const char *system_role = "<|message_system|>";
static const char *user_role = "<|message_user|>";
static const char *model_role = "<|message_model|>";
static const char *tool_role = "<|message_tool|>";
static const char *text_block = "<|content_text|>";
static const char *thinking_block = "<|content_thinking|>";

bool api_is(const Json *obj, enum json_type type) {
    return json_object_is_type(obj, type);
}

Json *api_field(const Json *obj, const char *key) {
    Json *value;
    return json_object_object_get_ex(obj, key, &value) ? value : nullptr;
}

static Text string_text(Json *obj) {
    if (!api_is(obj, json_type_string))
        return (Text){};
    return (Text){json_object_get_string(obj), json_object_get_string_len(obj)};
}

const char *api_string(Json *obj) {
    Text str = string_text(obj);
    return str.data && !memchr(str.data, 0, str.size) ? str.data : nullptr;
}

const char *api_json(Json *obj) {
    return json_object_to_json_string_ext(obj, JSON_C_TO_STRING_PLAIN | JSON_C_TO_STRING_NOSLASHESCAPE);
}

Json *api_parse(const char *data, size_t length) {
    struct json_tokener *parser = json_tokener_new_ex(64);
    if (!parser)
        fail("Cannot allocate JSON parser");
    json_tokener_set_flags(parser, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    Json *root = json_tokener_parse_ex(parser, data ? data : "", length);
    if (json_tokener_get_error(parser) != json_tokener_success) {
        json_object_put(root);
        root = nullptr;
    }
    json_tokener_free(parser);
    return root;
}

static bool is_string(Json *obj, const char *str) {
    Text value = string_text(obj);
    return value.data && text_equal(value, str);
}

static bool block(Tokenizer *t, Tokens *tokens, const char *role, const char *name,
                  const char *kind, Text content) {
    tokenizer_control(t, role, tokens);
    if (name && !tokenizer_try_encode(t, (Text){name, strlen(name)}, tokens))
        return false;
    tokenizer_control(t, kind, tokens);
    if (!tokenizer_try_encode(t, content, tokens))
        return false;
    tokenizer_control(t, "<|end_message|>", tokens);
    return true;
}

static bool text_content(Tokenizer *t, Tokens *tokens, const char *role, const char *name,
                         Json *content) {
    if (api_is(content, json_type_string))
        return block(t, tokens, role, name, text_block, string_text(content));
    if (!api_is(content, json_type_array))
        return false;
    for (size_t i = 0; i < json_object_array_length(content); ++i) {
        Json *part = json_object_array_get_idx(content, i);
        Json *value = api_is(part, json_type_string) ? part : api_field(part, "text");
        Json *type = api_field(part, "type");
        if ((!api_is(part, json_type_string) && !is_string(type, "text") &&
             !is_string(type, "input_text") && !is_string(type, "output_text")) ||
            !api_is(value, json_type_string) ||
            !block(t, tokens, role, name, text_block, string_text(value)))
            return false;
    }
    return true;
}

static int key_order(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static Json *ordered_object(Json *obj, bool recursive);

static Json *ordered(Json *obj) {
    if (api_is(obj, json_type_object))
        return ordered_object(obj, true);
    if (!api_is(obj, json_type_array))
        return json_object_get(obj);
    Json *copy = json_object_new_array();
    for (size_t i = 0; i < json_object_array_length(obj); ++i)
        json_object_array_add(copy, ordered(json_object_array_get_idx(obj, i)));
    return copy;
}

static Json *ordered_object(Json *obj, bool recursive) {
    Json *copy = json_object_new_object();
    size_t count = json_object_object_length(obj), n = 0;
    if (!count)
        return copy;
    const char **keys = allocate(count, sizeof *keys);
    json_object_object_foreach(obj, key, value) {
        (void)value;
        keys[n++] = key;
    }
    qsort(keys, count, sizeof *keys, key_order);
    for (size_t i = 0; i < count; ++i) {
        Json *value = api_field(obj, keys[i]);
        json_object_object_add(copy, keys[i], recursive ? ordered(value) : json_object_get(value));
    }
    free(keys);
    return copy;
}

bool api_has_tool(const Json *tools, const char *name) {
    for (size_t i = 0; tools && i < json_object_array_length(tools); ++i)
        if (is_string(api_field(json_object_array_get_idx(tools, i), "name"), name))
            return true;
    return false;
}

static const char *tools_from_json(ApiRequest *out, Api api, Json *root, Tokenizer *t,
                                   bool count_tokens) {
    Json *tools = api_field(root, "tools"), *choice = api_field(root, "tool_choice");
    Json *mode = api == API_MESSAGES ? api_field(choice, "type") : choice;
    out->parallel_tools = true;
    if (api == API_MESSAGES) {
        if (choice && !api_is(choice, json_type_object))
            return "tool_choice must be an object";
        out->parallel_tools = !json_object_get_boolean(api_field(choice, "disable_parallel_tool_use"));
    } else {
        Json *parallel = api_field(root, "parallel_tool_calls");
        if (parallel && !api_is(parallel, json_type_boolean))
            return "parallel_tool_calls must be a boolean";
        out->parallel_tools = !parallel || json_object_get_boolean(parallel);
    }
    if (mode && !is_string(mode, "auto") && !is_string(mode, "none") && !count_tokens)
        return "tool_choice supports auto and none";
    if (is_string(mode, "none") || !tools)
        return nullptr;
    if (!api_is(tools, json_type_array))
        return "tools must be an array";

    out->tools = json_object_new_array();
    for (size_t i = 0; i < json_object_array_length(tools); ++i) {
        Json *item = json_object_array_get_idx(tools, i);
        Json *type = api_field(item, "type");
        Json *function = api == API_CHAT ? api_field(item, "function") : item;
        Json *name = api_field(function, "name"), *description = api_field(function, "description");
        Json *schema = api_field(function, api == API_MESSAGES ? "input_schema" : "parameters");
        const char *name_str = api_string(name);
        if ((api == API_MESSAGES ? type && !is_string(type, "custom") : !is_string(type, "function")) ||
            !name_str || !*name_str || strlen(name_str) > 128 || api_has_tool(out->tools, name_str) ||
            (description && !api_is(description, json_type_string)) ||
            (schema && !api_is(schema, json_type_object)))
            return "Expected distinct client-side function tools with object schemas";
        Json *spec = json_object_new_object();
        json_object_object_add(spec, "description", description ? json_object_get(description)
                                                               : json_object_new_string(""));
        json_object_object_add(spec, "name", json_object_get(name));
        json_object_object_add(spec, "parameters", schema ? ordered(schema) : json_object_new_object());
        json_object_object_add(spec, "type", json_object_new_string("function"));
        json_object_array_add(out->tools, spec);
    }
    if (json_object_array_length(out->tools)) {
        const char *serialized = api_json(out->tools);
        if (!block(t, &out->tokens, system_role, "tool_declare", "<|content_xml|>",
                   (Text){serialized, strlen(serialized)}))
            return "Cannot tokenize tool definitions";
    }
    return nullptr;
}

static bool tool_call(Tokenizer *t, Tokens *tokens, GHashTable *names, const char *id,
                      Json *name, Json *args) {
    const char *str = api_string(name);
    if (!id || !str || !*str || !api_is(args, json_type_object) || g_hash_table_contains(names, id))
        return false;
    g_hash_table_insert(names, (gpointer)id, (gpointer)str);
    Json *body = json_object_new_object();
    json_object_object_add(body, "name", json_object_get(name));
    json_object_object_add(body, "args", ordered_object(args, false));
    const char *serialized = api_json(body);
    bool ok = block(t, tokens, model_role, str, "<|content_invoke_tool_json|>",
                    (Text){serialized, strlen(serialized)});
    json_object_put(body);
    return ok;
}

static bool chat_message(Tokenizer *t, Tokens *tokens, GHashTable *names, Json *msg,
                         const char *role) {
    Json *content = api_field(msg, "content");
    const char *name = api_string(api_field(msg, "name"));
    if (role == tool_role) {
        const char *id = api_string(api_field(msg, "tool_call_id"));
        const char *called = id ? g_hash_table_lookup(names, id) : nullptr;
        return called && text_content(t, tokens, tool_role, called, content);
    }
    if (role != model_role)
        return text_content(t, tokens, role, nullptr, content);

    Json *thinking = api_field(msg, "reasoning_content");
    Json *calls = api_field(msg, "tool_calls");
    if (thinking && (!api_is(thinking, json_type_string) ||
                     !block(t, tokens, model_role, name, thinking_block, string_text(thinking))))
        return false;
    if (content && !(is_string(content, "") && (calls || thinking)) &&
        !text_content(t, tokens, model_role, name, content))
        return false;
    if (!calls)
        return content || thinking;
    if (!api_is(calls, json_type_array))
        return false;
    for (size_t i = 0; i < json_object_array_length(calls); ++i) {
        Json *call = json_object_array_get_idx(calls, i);
        Json *fn = api_field(call, "function"), *arg = api_field(fn, "arguments");
        const char *id = api_string(api_field(call, "id"));
        Text serialized = string_text(arg);
        Json *args = serialized.size ? api_parse(serialized.data, serialized.size) : json_object_new_object();
        bool ok = is_string(api_field(call, "type"), "function") && (!arg || serialized.data) &&
                  tool_call(t, tokens, names, id, api_field(fn, "name"), args);
        json_object_put(args);
        if (!ok)
            return false;
    }
    return true;
}

static bool messages_message(Tokenizer *t, Tokens *tokens, GHashTable *names, Json *msg,
                             const char *role) {
    Json *content = api_field(msg, "content");
    if (!api_is(content, json_type_array) || role == system_role)
        return text_content(t, tokens, role, nullptr, content);
    for (size_t i = 0; i < json_object_array_length(content); ++i) {
        Json *part = json_object_array_get_idx(content, i);
        Json *type = api_field(part, "type");
        if (is_string(type, "text")) {
            Text value = string_text(api_field(part, "text"));
            if (!value.data || !block(t, tokens, role, nullptr, text_block, value))
                return false;
        } else if (role == model_role && is_string(type, "thinking")) {
            Text value = string_text(api_field(part, "thinking"));
            if (!value.data || !block(t, tokens, role, nullptr, thinking_block, value))
                return false;
        } else if (role == model_role && is_string(type, "tool_use")) {
            if (!tool_call(t, tokens, names, api_string(api_field(part, "id")),
                           api_field(part, "name"), api_field(part, "input")))
                return false;
        } else if (role == user_role && is_string(type, "tool_result")) {
            const char *id = api_string(api_field(part, "tool_use_id"));
            const char *name = id ? g_hash_table_lookup(names, id) : nullptr;
            Json *result = api_field(part, "content");
            if (!name || !(result ? text_content(t, tokens, tool_role, name, result)
                                  : block(t, tokens, tool_role, name, text_block, (Text){"", 0})))
                return false;
        } else {
            return false;
        }
    }
    return true;
}

static const char *conversation(ApiRequest *out, Api api, Json *root, Tokenizer *t,
                                const char *effort, bool count_tokens) {
    Json *messages = api_field(root, "messages"), *system = api_field(root, "system");
    if (!api_is(messages, json_type_array) || !json_object_array_length(messages))
        return "messages must be a nonempty array";
    Tokens *tokens = &out->tokens;
    if (api == API_MESSAGES && system && !text_content(t, tokens, system_role, nullptr, system))
        return "system must contain text";

    GHashTable *names = g_hash_table_new(g_str_hash, g_str_equal);
    const char *error = nullptr;
    bool emitted_effort = false;
    const char *role = nullptr;
    for (size_t i = 0; i < json_object_array_length(messages); ++i) {
        Json *msg = json_object_array_get_idx(messages, i), *field = api_field(msg, "role");
        if (is_string(field, "user"))
            role = user_role;
        else if (is_string(field, "assistant"))
            role = model_role;
        else if (is_string(field, "system") || (api == API_CHAT && is_string(field, "developer")))
            role = system_role;
        else if (api == API_CHAT && is_string(field, "tool"))
            role = tool_role;
        else {
            error = "Unknown message role";
            break;
        }
        if (!emitted_effort && role != system_role) {
            tokenizer_effort(t, effort, tokens);
            emitted_effort = true;
        }
        bool valid = api == API_CHAT ? chat_message(t, tokens, names, msg, role)
                                     : messages_message(t, tokens, names, msg, role);
        if (!valid) {
            error = "Invalid message content or tool history. Use text and client-side function tools";
            break;
        }
        if (role == model_role)
            tokenizer_control(t, "<|content_model_end_sampling|>", tokens);
    }
    g_hash_table_unref(names);
    if (!error && !emitted_effort)
        tokenizer_effort(t, effort, tokens);
    if (!error && api == API_MESSAGES && role == model_role && !count_tokens)
        error = "End the conversation with a user message to generate a reply";
    return error;
}

static const char *responses_input(ApiRequest *out, Json *root, Tokenizer *t, const char *effort) {
    Json *instructions = api_field(root, "instructions"), *input = api_field(root, "input");
    Tokens *tokens = &out->tokens;
    if (api_field(root, "previous_response_id") || api_field(root, "conversation"))
        return "Send full input history for each response";
    if (instructions && (!api_is(instructions, json_type_string) ||
                         !text_content(t, tokens, system_role, nullptr, instructions)))
        return "instructions must be a string";
    if (api_is(input, json_type_string)) {
        tokenizer_effort(t, effort, tokens);
        return text_content(t, tokens, user_role, nullptr, input) ? nullptr : "Cannot tokenize input";
    }
    if (!api_is(input, json_type_array) || !json_object_array_length(input))
        return "input must be a string or a nonempty array";

    GHashTable *names = g_hash_table_new(g_str_hash, g_str_equal);
    const char *error = nullptr;
    bool emitted_effort = false, assistant = false;
    for (size_t i = 0; i < json_object_array_length(input); ++i) {
        Json *item = json_object_array_get_idx(input, i);
        Json *type = api_field(item, "type"), *role = api_field(item, "role");
        bool call = is_string(type, "function_call");
        bool result = is_string(type, "function_call_output");
        bool message = !type || is_string(type, "message");
        bool system = message && (is_string(role, "system") || is_string(role, "developer"));
        bool model = call || (message && is_string(role, "assistant"));
        if (!emitted_effort && !system) {
            tokenizer_effort(t, effort, tokens);
            emitted_effort = true;
        }
        if (assistant && !model)
            tokenizer_control(t, "<|content_model_end_sampling|>", tokens);
        assistant = model;
        Json *content = api_field(item, "content");
        bool valid;
        if (call) {
            Text serialized = string_text(api_field(item, "arguments"));
            Json *args = serialized.data ? api_parse(serialized.data, serialized.size) : nullptr;
            valid = tool_call(t, tokens, names, api_string(api_field(item, "call_id")),
                              api_field(item, "name"), args);
            json_object_put(args);
        } else if (result) {
            const char *id = api_string(api_field(item, "call_id"));
            const char *name = id ? g_hash_table_lookup(names, id) : nullptr;
            valid = name && text_content(t, tokens, tool_role, name, api_field(item, "output"));
        } else if (system || model || (message && is_string(role, "user"))) {
            const char *marker = system ? system_role : model ? model_role : user_role;
            valid = text_content(t, tokens, marker, nullptr, content);
        } else {
            valid = false;
        }
        if (!valid) {
            error = "Invalid input. Use text and client-side function call items";
            break;
        }
    }
    g_hash_table_unref(names);
    if (!error && assistant)
        tokenizer_control(t, "<|content_model_end_sampling|>", tokens);
    if (!error && !emitted_effort)
        tokenizer_effort(t, effort, tokens);
    return error;
}

static bool real_option(Json *value, float *out, double min, double max) {
    if (!value)
        return true;
    if (!api_is(value, json_type_int) && !api_is(value, json_type_double))
        return false;
    double real = json_object_get_double(value);
    if (!isfinite(real) || real < min || real > max)
        return false;
    *out = real;
    return true;
}

static const char *generation(ApiRequest *out, Api api, Json *root) {
    Json *max = api_field(root, "max_completion_tokens");
    if (!max || api == API_MESSAGES)
        max = api_field(root, "max_tokens");
    if (api == API_RESPONSES)
        max = api_field(root, "max_output_tokens");
    if (max || api == API_MESSAGES) {
        int64_t count = json_object_get_int64(max);
        if (!api_is(max, json_type_int) || count < 1 || count > INT32_MAX)
            return "max_tokens must be a positive integer";
        out->max_tokens = count;
    }
    Json *stream = api_field(root, "stream"), *seed = api_field(root, "seed");
    if (stream && !api_is(stream, json_type_boolean))
        return "stream must be a boolean";
    out->stream = json_object_get_boolean(stream);
    out->include_usage = json_object_get_boolean(api_field(api_field(root, "stream_options"), "include_usage"));
    if (seed) {
        int64_t value = json_object_get_int64(seed);
        if (!api_is(seed, json_type_int) || value < 0 || value > UINT32_MAX)
            return "seed must be an unsigned 32-bit integer";
        out->seed = value;
    }
    if (!real_option(api_field(root, "temperature"), &out->temperature, 0, api == API_MESSAGES ? 1 : 2) ||
        !real_option(api_field(root, "top_p"), &out->top_p, 0, 1) || out->top_p <= 0)
        return "Invalid temperature or top_p";
    Json *n = api_field(root, "n");
    if (n && (!api_is(n, json_type_int) || json_object_get_int64(n) != 1))
        return "Only one completion per request is supported";

    Json *stops = api_field(root, api == API_CHAT ? "stop" : "stop_sequences");
    if (!stops)
        return nullptr;
    if (api == API_CHAT && api_is(stops, json_type_string)) {
        out->stops = json_object_new_array();
        json_object_array_add(out->stops, json_object_get(stops));
    } else if (api_is(stops, json_type_array) && json_object_array_length(stops) <= 32) {
        out->stops = json_object_get(stops);
    } else {
        return "Expected up to 32 stop strings";
    }
    for (size_t i = 0; i < json_object_array_length(out->stops); ++i) {
        const char *stop = api_string(json_object_array_get_idx(out->stops, i));
        if (!stop || !*stop || strlen(stop) > 256)
            return "Stop strings must be 1–256 bytes of text";
    }
    return nullptr;
}

const char *api_request(ApiRequest *out, Api api, Json *root, Tokenizer *t, const char *effort,
                        float temperature, int max_tokens, unsigned seed, bool count_tokens) {
    *out = (ApiRequest){.temperature = temperature, .top_p = 1, .max_tokens = max_tokens, .seed = seed};
    if (!api_is(root, json_type_object))
        return "Expected a JSON object";
    const char *model = api_string(api_field(root, "model"));
    if (!model || strcasecmp(model, INK_API_MODEL))
        return "Set model to " INK_API_MODEL;

    Json *setting = api_field(root, "reasoning_effort");
    if (api == API_RESPONSES)
        setting = api_field(api_field(root, "reasoning"), "effort");
    if (api == API_MESSAGES) {
        setting = api_field(api_field(root, "output_config"), "effort");
        Json *thinking = api_field(api_field(root, "thinking"), "type");
        if (is_string(thinking, "disabled")) {
            setting = nullptr;
            effort = "0";
        }
    }
    if (setting) {
        const char *name = api_string(setting);
        effort = name ? tokenizer_effort_value(name) : nullptr;
        if (!effort)
            return "Unknown reasoning effort";
    }
    const char *error = count_tokens ? nullptr : generation(out, api, root);
    if (!error)
        error = tools_from_json(out, api, root, t, count_tokens);
    if (error)
        return error;
    return api == API_RESPONSES ? responses_input(out, root, t, effort)
                                : conversation(out, api, root, t, effort, count_tokens);
}

void api_request_clear(ApiRequest *request) {
    free(request->tokens.data);
    json_object_put(request->tools);
    json_object_put(request->stops);
}
