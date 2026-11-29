#ifndef INK_API_H
#define INK_API_H

#include "tokenizer.h"

#include <glib.h>
#include <json-c/json.h>

#define INK_API_MODEL "inkling-2-mini"
#define INK_API_PORT 3987

typedef json_object Json;
typedef enum { API_CHAT, API_MESSAGES, API_RESPONSES } Api;
typedef enum { OUTPUT_TEXT, OUTPUT_THINKING } Output;

typedef struct {
    Tokens tokens;
    Json *tools, *stops;
    int max_tokens;
    float temperature, top_p;
    unsigned seed;
    bool stream, include_usage, parallel_tools;
} ApiRequest;

Json *api_parse(const char *data, size_t length);
Json *api_field(const Json *obj, const char *key);
const char *api_string(Json *obj);
const char *api_json(Json *obj);
bool api_is(const Json *obj, enum json_type type);
const char *api_request(ApiRequest *out, Api api, Json *root, Tokenizer *tokenizer,
                        const char *effort, float temperature, int max_tokens, unsigned seed,
                        bool count_tokens);
void api_request_clear(ApiRequest *request);
bool api_has_tool(const Json *tools, const char *name);

typedef struct ApiReply ApiReply;
ApiReply *api_reply_open(Api api, const ApiRequest *request, uint64_t id);
void api_reply_close(ApiReply *reply);
void api_reply_start(ApiReply *reply);
void api_reply_heartbeat(ApiReply *reply);
void api_reply_output(ApiReply *reply, Output kind, Text text);
void api_reply_reasoning_token(ApiReply *reply);
bool api_reply_tool(ApiReply *reply, Text text);
void api_reply_error(ApiReply *reply, const char *error);
Json *api_reply_finish(ApiReply *reply, int output_tokens, bool length, const char *stop);
GString *api_reply_events(ApiReply *reply);
Json *api_error(Api api, int status, const char *message);

#endif
