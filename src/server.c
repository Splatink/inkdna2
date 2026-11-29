#include "server.h"
#include "chat_decode.h"
#include "sampling.h"

#include <errno.h>
#include <glib-unix.h>
#include <ifaddrs.h>
#include <libsoup/soup.h>
#include <math.h>
#include <net/if.h>
#include <netinet/in.h>
#include <openssl/crypto.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>

enum { body_limit = 8 * 1024 * 1024, queue_limit = 8, write_timeout = 30, decode_window = 32 };

typedef enum { NO_ROUTE, HEALTH, MODELS, MODEL, CHAT, MESSAGES, COUNT, RESPONSES } Route;

typedef struct {
    SoupServerMessage *message;
    Api api;
    ApiRequest request;
    ApiReply *reply;
    ChatDecode decode;
    int prefilled, generated, limit, token;
    double start, decode_start, last_write;
    double prefill_seconds, decode_seconds;
    double reload_seconds, migration_seconds, first_token_seconds, decode_window_seconds;
    bool pending_chunk, submit_token;
} Job;

typedef struct {
    ServerOptions options;
    const Gguf *model;
    Tokenizer *tokenizer;
    Tui *tui;
    Engine *engine;
    SoupServer *http;
    GMainLoop *loop;
    GQueue queue;
    Job *active;
    float *logits;
    const char *key;
    uint64_t next_id, served;
    guint idle;
    bool reopen, benchmark;
} Server;

static Route route(const char *path) {
    if (!strcmp(path, "/health")) return HEALTH;
    if (!strcmp(path, "/v1/models")) return MODELS;
    if (g_str_has_prefix(path, "/v1/models/")) return MODEL;
    if (!strcmp(path, "/v1/chat/completions")) return CHAT;
    if (!strcmp(path, "/v1/responses")) return RESPONSES;
    if (!strcmp(path, "/v1/messages")) return MESSAGES;
    if (!strcmp(path, "/v1/messages/count_tokens")) return COUNT;
    return NO_ROUTE;
}

static Api protocol(Route endpoint, SoupServerMessage *msg) {
    if (endpoint == RESPONSES)
        return API_RESPONSES;
    SoupMessageHeaders *headers = soup_server_message_get_request_headers(msg);
    return endpoint == MESSAGES || endpoint == COUNT ||
                   ((endpoint == MODELS || endpoint == MODEL || endpoint == NO_ROUTE) &&
                    soup_message_headers_get_one(headers, "anthropic-version"))
               ? API_MESSAGES : API_CHAT;
}

static void send_json(SoupServerMessage *msg, int status, Json *obj) {
    const char *data = api_json(obj);
    soup_server_message_set_status(msg, status, nullptr);
    soup_server_message_set_response(msg, "application/json", SOUP_MEMORY_COPY, data, strlen(data));
    json_object_put(obj);
}

static void send_error(SoupServerMessage *msg, Api api, int status, const char *error) {
    send_json(msg, status, api_error(api, status, error));
}

static void put_string(Json *obj, const char *key, const char *value) {
    json_object_object_add(obj, key, json_object_new_string(value));
}

static Json *model_info(Api api) {
    Json *info = json_object_new_object();
    put_string(info, "id", INK_API_MODEL);
    if (api == API_CHAT) {
        put_string(info, "object", "model");
        put_string(info, "owned_by", "inkdna");
        json_object_object_add(info, "created", json_object_new_int64(0));
    } else {
        put_string(info, "type", "model");
        put_string(info, "display_name", "Inkling 2 Mini");
        put_string(info, "created_at", "2026-11-20T00:00:00Z");
    }
    return info;
}

static Json *model_list(Api api) {
    Json *obj = json_object_new_object(), *list = json_object_new_array();
    json_object_array_add(list, model_info(api));
    json_object_object_add(obj, "data", list);
    if (api == API_CHAT)
        put_string(obj, "object", "list");
    else {
        put_string(obj, "first_id", INK_API_MODEL);
        put_string(obj, "last_id", INK_API_MODEL);
        json_object_object_add(obj, "has_more", json_object_new_boolean(false));
    }
    return obj;
}

static bool authorized(Server *server, SoupServerMessage *msg) {
    if (!server->key || !*server->key)
        return true;
    SoupMessageHeaders *headers = soup_server_message_get_request_headers(msg);
    const char *key = soup_message_headers_get_one(headers, "x-api-key");
    const char *auth = soup_message_headers_get_one(headers, "Authorization");
    if (auth && !g_ascii_strncasecmp(auth, "Bearer ", 7))
        key = auth + 7;
    size_t size = strlen(server->key);
    return key && strlen(key) == size && CRYPTO_memcmp(key, server->key, size) == 0;
}

static void body_chunk(SoupServerMessage *msg, GBytes *chunk, gpointer context) {
    GByteArray *buffer = context;
    if (soup_server_message_get_status(msg))
        return;
    gsize size;
    const void *data = g_bytes_get_data(chunk, &size);
    if (size > body_limit - buffer->len) {
        GUri *uri = soup_server_message_get_uri(msg);
        Api api = protocol(route(g_uri_get_path(uri)), msg);
        soup_message_headers_replace(soup_server_message_get_response_headers(msg), "Connection", "close");
        send_error(msg, api, 413, "Request exceeds the 8 MiB body limit");
    } else {
        g_byte_array_append(buffer, data, size);
    }
}

static void early(SoupServer *http, SoupServerMessage *msg, const char *path,
                  GHashTable *query, gpointer context) {
    (void)http;
    (void)query;
    Server *server = context;
    Route endpoint = route(path);
    Api api = protocol(endpoint, msg);
    SoupMessageHeaders *headers = soup_server_message_get_request_headers(msg);
    soup_message_body_set_accumulate(soup_server_message_get_request_body(msg), false);
    bool post = endpoint == CHAT || endpoint == MESSAGES || endpoint == COUNT || endpoint == RESPONSES;
    const char *method = soup_server_message_get_method(msg);
    bool method_ok = post ? !strcmp(method, "POST") : !strcmp(method, "GET") || !strcmp(method, "HEAD");
    if (endpoint != HEALTH && !authorized(server, msg))
        send_error(msg, api, 401, "Invalid API key");
    else if (!endpoint)
        send_error(msg, api, 404, "Unknown endpoint");
    else if (!method_ok) {
        soup_message_headers_replace(soup_server_message_get_response_headers(msg), "Allow",
                                     post ? "POST" : "GET, HEAD");
        send_error(msg, api, 405, "Method not allowed");
    } else if (soup_message_headers_get_content_length(headers) > body_limit) {
        send_error(msg, api, 413, "Request exceeds the 8 MiB body limit");
    }
    if (soup_server_message_get_status(msg)) {
        soup_message_headers_replace(soup_server_message_get_response_headers(msg), "Connection", "close");
        return;
    }
    if (!post)
        return;
    GByteArray *buffer = g_byte_array_new();
    g_object_set_data_full(G_OBJECT(msg), "ink-request-body", buffer, (GDestroyNotify)g_byte_array_unref);
    g_signal_connect(msg, "got-chunk", G_CALLBACK(body_chunk), buffer);
}

static bool disconnected(Job *job) {
    GSocket *socket = soup_server_message_get_socket(job->message);
    if (!socket || g_socket_is_closed(socket))
        return true;
    struct pollfd p = {.fd = g_socket_get_fd(socket), .events = POLLRDHUP};
    return poll(&p, 1, 0) > 0 && (p.revents & (POLLHUP | POLLRDHUP | POLLERR | POLLNVAL));
}

static void job_close(Job *job) {
    if (job->reply) {
        api_reply_close(job->reply);
        g_string_free(job->decode.pending, true);
    }
    api_request_clear(&job->request);
    g_object_unref(job->message);
    g_free(job);
}

static void abort_connection(Job *job) {
    GIOStream *stream = soup_server_message_steal_connection(job->message);
    if (stream) {
        g_io_stream_close(stream, nullptr, nullptr);
        g_object_unref(stream);
    }
}

static void job_active_close(Server *server) {
    Job *job = server->active;
    server->active = nullptr;
    g_signal_handlers_disconnect_by_data(job->message, server);
    job_close(job);
    if (server->tui) {
        tui_requests(server->tui, server->served, server->queue.length, false);
        tui_inference(server->tui, "Idle", 0, 0, engine_position(server->engine));
    }
}

static void dashboard_configure(Server *s) {
    tui_configure(s->tui, s->options.engine.context, s->options.engine.batch,
                  s->options.engine.q8_kv, engine_global_kv_device_tokens(s->engine));
}

static void load_engine(Server *s) {
    if (s->tui)
        tui_status(s->tui, "Loading model weights on GPU");
    s->engine = engine_open(s->model, s->options.engine);
    if (s->tui) {
        tui_gpu_ready(s->tui);
        dashboard_configure(s);
        tui_status(s->tui, "Ready");
    }
}

static gboolean step(gpointer context);

static void schedule(Server *s) {
    if (!s->idle && (s->active ? !s->active->pending_chunk : !g_queue_is_empty(&s->queue)))
        s->idle = g_idle_add(step, s);
}

static void chunk_written(SoupServerMessage *msg, gpointer context) {
    Server *s = context;
    if (s->active && s->active->message == msg) {
        s->active->pending_chunk = false;
        schedule(s);
    }
}

static void flush_events(Job *job) {
    GString *events = api_reply_events(job->reply);
    if (!events->len)
        return;
    SoupMessageBody *body = soup_server_message_get_response_body(job->message);
    soup_message_body_append(body, SOUP_MEMORY_COPY, events->str, events->len);
    g_string_truncate(events, 0);
    job->pending_chunk = true;
    job->last_write = monotonic_seconds();
    soup_server_message_unpause(job->message);
}

static void job_start(Server *s, Job *job) {
    if (s->reopen) {
        double start = monotonic_seconds();
        engine_close(s->engine);
        load_engine(s);
        job->reload_seconds = monotonic_seconds() - start;
        s->reopen = false;
    }
    engine_reset(s->engine);
    job->start = monotonic_seconds();
    job->reply = api_reply_open(job->api, &job->request, ++s->next_id);
    job->decode.pending = g_string_new(nullptr);
    if (s->benchmark) {
        int resident = engine_global_kv_device_tokens(s->engine);
        fprintf(stderr, "Serve benchmark request=%llu prompt=%zu prior=0 limit=%d batch=%d "
                        "global=%s sliding=FP32 device=%d host=%d reload=%.6f s\n",
                (unsigned long long)s->served + 1, job->request.tokens.count, job->limit,
                s->options.engine.batch, s->options.engine.q8_kv ? "Q8_0" : "FP32", resident,
                s->options.engine.context - resident, job->reload_seconds);
    }
    if (s->tui) {
        tui_begin_request(s->tui);
        tui_requests(s->tui, s->served, s->queue.length, true);
        tui_inference(s->tui, "Prefill", 0, job->request.tokens.count, 0);
    }
    if (job->request.stream) {
        SoupMessageHeaders *headers = soup_server_message_get_response_headers(job->message);
        soup_message_headers_set_content_type(headers, "text/event-stream", nullptr);
        soup_message_headers_set_encoding(headers, SOUP_ENCODING_CHUNKED);
        soup_message_headers_replace(headers, "Cache-Control", "no-cache");
        soup_message_headers_replace(headers, "X-Accel-Buffering", "no");
        soup_message_body_set_accumulate(soup_server_message_get_response_body(job->message), false);
        soup_server_message_set_status(job->message, 200, nullptr);
        g_signal_connect(job->message, "wrote-chunk", G_CALLBACK(chunk_written), s);
        api_reply_start(job->reply);
        flush_events(job);
    }
}

static void benchmark_window(const char *phase, int start, int count, double seconds) {
    fprintf(stderr, "Serve benchmark %s [%d,%d) %.6f s %.2f t/s\n", phase, start, start + count,
            seconds, count / seconds);
}

static void benchmark_finish(Server *s, Job *job, bool length, const char *error) {
    int steps = job->generated ? job->generated - 1 : 0;
    int remaining = steps % decode_window;
    if (remaining)
        benchmark_window("decode-window", job->prefilled + steps - remaining, remaining,
                         job->decode_window_seconds);
    int resident = engine_global_kv_device_tokens(s->engine);
    fprintf(stderr, "Serve benchmark result=%s generated=%d decode-steps=%d "
                    "prefill=%.6f s first-token=%.6f s decode=%.6f s migration=%.6f s "
                    "device=%d host=%d\n", error ? "error" : length ? "length" : "stop",
            job->generated, steps, job->prefill_seconds, job->first_token_seconds,
            job->decode_seconds, job->migration_seconds, resident, s->options.engine.context - resident);
}

static void finish(Server *s, Job *job, bool length, const char *error) {
    if (!error && !chat_decode_finish(&job->decode, job->reply, length))
        error = "Inkling returned an invalid tool call";
    if (error)
        tui_diagnostic(s->tui, TUI_ERROR, "Request %llu: %s", (unsigned long long)s->next_id, error);
    if (s->benchmark)
        benchmark_finish(s, job, length, error);
    if (job->request.stream) {
        if (error)
            api_reply_error(job->reply, error);
        else
            api_reply_finish(job->reply, job->generated, length, job->decode.stop);
        flush_events(job);
        soup_message_body_complete(soup_server_message_get_response_body(job->message));
        soup_server_message_unpause(job->message);
    } else {
        if (error)
            send_error(job->message, job->api, 500, error);
        else
            send_json(job->message, 200, api_reply_finish(job->reply, job->generated, length, job->decode.stop));
        soup_server_message_unpause(job->message);
    }
    ++s->served;
    job_active_close(s);
}

static void prefill(Server *s, Job *job) {
    Tokens tokens = job->request.tokens;
    int count = MIN((int)tokens.count - job->prefilled, s->options.engine.batch);
    bool final = job->prefilled + count == (int)tokens.count;
    double start = monotonic_seconds();
    engine_submit(s->engine, tokens.data + job->prefilled, count, final ? s->logits : nullptr);
    double end = monotonic_seconds();
    job->prefill_seconds += end - start;
    if (s->benchmark)
        benchmark_window("prefill-window", job->prefilled, count, end - start);
    job->prefilled += count;
    if (s->tui) {
        tui_work(s->tui, TUI_PREFILL, count, end - start,
                 job->prefilled / (end - job->start), job->prefilled / job->prefill_seconds);
        tui_inference(s->tui, "Prefill", job->prefilled, tokens.count, engine_position(s->engine));
    }
    if (final) {
        if (engine_decode_needs_migration(s->engine, job->limit)) {
            if (s->tui)
                tui_inference(s->tui, "Preparing generation (moving KV to VRAM)", 0, 0,
                              engine_position(s->engine));
            double migration_start = monotonic_seconds();
            s->reopen = engine_prepare_decode(s->engine, job->limit);
            job->migration_seconds = monotonic_seconds() - migration_start;
            if (s->tui)
                dashboard_configure(s);
        }
        job->decode_start = monotonic_seconds();
    }
}

static void decode(Server *s, Job *job) {
    double start = monotonic_seconds();
    if (job->submit_token)
        engine_submit(s->engine, &job->token, 1, s->logits);
    job->token = sample_token(s->logits, engine_vocab(s->engine), job->request.temperature,
                              job->request.top_p, &job->request.seed);
    double end = monotonic_seconds();
    if (job->token < 0) {
        finish(s, job, false, "Inkling returned nonfinite logits");
        return;
    }
    if (job->submit_token)
        job->decode_seconds += end - start;
    ++job->generated;
    if (s->benchmark) {
        if (job->submit_token) {
            int steps = job->generated - 1;
            job->decode_window_seconds += end - start;
            if (steps % decode_window == 0) {
                benchmark_window("decode-window", job->prefilled + steps - decode_window, decode_window,
                                 job->decode_window_seconds);
                job->decode_window_seconds = 0;
            }
        } else {
            job->first_token_seconds = job->reload_seconds + end - job->start;
        }
    }
    if (s->tui) {
        int steps = job->generated - 1;
        tui_work(s->tui, TUI_DECODE, job->submit_token, job->submit_token ? end - start : 0,
                 job->generated / (end - job->decode_start),
                 steps ? steps / job->decode_seconds : NAN);
        tui_inference(s->tui, "Decode", job->generated, job->limit, engine_position(s->engine));
    }
    if (tokenizer_stop(s->tokenizer, job->token)) {
        finish(s, job, false, nullptr);
        return;
    }
    if (!chat_decode_token(&job->decode, s->tokenizer, job->reply, &job->request, job->token)) {
        finish(s, job, false, "Inkling returned an invalid tool call");
        return;
    }
    if (job->decode.stop || job->generated == job->limit)
        finish(s, job, !job->decode.stop, nullptr);
    else
        job->submit_token = true;
}

static gboolean step(gpointer context) {
    Server *s = context;
    s->idle = 0;
    if (!s->active) {
        while (!g_queue_is_empty(&s->queue)) {
            Job *job = g_queue_pop_head(&s->queue);
            if (disconnected(job)) {
                abort_connection(job);
                job_close(job);
                continue;
            }
            s->active = job;
            job_start(s, job);
            break;
        }
    }
    Job *job = s->active;
    if (job && !job->pending_chunk) {
        if (disconnected(job)) {
            abort_connection(job);
            job_active_close(s);
        } else if (job->prefilled < (int)job->request.tokens.count)
            prefill(s, job);
        else
            decode(s, job);
        if (s->active && job->request.stream) {
            if (!api_reply_events(job->reply)->len && monotonic_seconds() - job->last_write >= 5)
                api_reply_heartbeat(job->reply);
            flush_events(job);
        }
    }
    schedule(s);
    return G_SOURCE_REMOVE;
}

static void request(SoupServer *http, SoupServerMessage *msg, const char *path,
                    GHashTable *query, gpointer context) {
    (void)http;
    (void)query;
    Server *s = context;
    Route endpoint = route(path);
    Api api = protocol(endpoint, msg);
    if (endpoint == HEALTH) {
        Json *obj = json_object_new_object();
        put_string(obj, "status", "ok");
        send_json(msg, 200, obj);
        return;
    }
    if (endpoint == MODELS) {
        send_json(msg, 200, model_list(api));
        return;
    }
    if (endpoint == MODEL) {
        if (strcmp(path + strlen("/v1/models/"), INK_API_MODEL))
            send_error(msg, api, 404, "Unknown model");
        else
            send_json(msg, 200, model_info(api));
        return;
    }
    if (endpoint != COUNT && s->queue.length >= queue_limit) {
        soup_message_headers_replace(soup_server_message_get_response_headers(msg), "Retry-After", "1");
        send_error(msg, api, 503, "Inference queue is full");
        return;
    }

    GByteArray *data = g_object_steal_data(G_OBJECT(msg), "ink-request-body");
    g_signal_handlers_disconnect_by_data(msg, data);
    Json *body = api_parse((const char *)data->data, data->len);
    g_byte_array_unref(data);
    ApiRequest input;
    const char *error = api_request(&input, api, body, s->tokenizer, s->options.effort,
                                    s->options.temperature, s->options.max_tokens,
                                    s->options.seed + (unsigned)s->next_id, endpoint == COUNT);
    json_object_put(body);
    if (error) {
        send_error(msg, api, 400, error);
    } else if (endpoint == COUNT) {
        Json *usage = json_object_new_object();
        json_object_object_add(usage, "input_tokens", json_object_new_int64(input.tokens.count));
        send_json(msg, 200, usage);
    } else if (input.tokens.count >= (size_t)s->options.engine.context) {
        send_error(msg, api, 400, "Prompt leaves no room for generation in the context window");
    } else {
        Job *job = g_new0(Job, 1);
        job->message = g_object_ref(msg);
        job->api = api;
        job->request = input;
        job->limit = MIN(input.max_tokens, s->options.engine.context - (int)input.tokens.count);
        soup_server_message_pause(msg);
        g_queue_push_tail(&s->queue, job);
        schedule(s);
        return;
    }
    api_request_clear(&input);
}

static const char *bind_failure(const GError *error) {
    if (g_error_matches(error, G_IO_ERROR, G_IO_ERROR_ADDRESS_IN_USE))
        return "Address already in use";
    if (g_error_matches(error, G_IO_ERROR, G_IO_ERROR_PERMISSION_DENIED))
        return "Permission denied";
    if (g_error_matches(error, G_IO_ERROR, G_IO_ERROR_NOT_SUPPORTED))
        return "Address family unavailable";
    return "Socket bind failed";
}

static bool listen_ip(Server *s, GInetAddress *ip, const char *interface) {
    GSocketAddress *socket = g_inet_socket_address_new(ip, INK_API_PORT);
    GError *error = nullptr;
    bool ok = soup_server_listen(s->http, socket, 0, &error);
    if (!ok) {
        if (s->tui) {
            const char *family = g_inet_address_get_family(ip) == G_SOCKET_FAMILY_IPV4 ? "IPv4" : "IPv6";
            tui_diagnostic(s->tui, TUI_WARNING, "Cannot listen on %s, port %d (%s): %s",
                           interface, INK_API_PORT, family, bind_failure(error));
        } else {
            char *address = g_inet_address_to_string(ip);
            tui_diagnostic(nullptr, TUI_WARNING, "Cannot listen on %s port %d (%s)",
                           address, INK_API_PORT, error->message);
            g_free(address);
        }
        g_error_free(error);
    } else if (s->tui)
        tui_listener(s->tui, interface, INK_API_PORT);
    g_object_unref(socket);
    return ok;
}

static void listen_local(Server *s) {
    GInetAddress *ip4 = g_inet_address_new_loopback(G_SOCKET_FAMILY_IPV4);
    GInetAddress *ip6 = g_inet_address_new_loopback(G_SOCKET_FAMILY_IPV6);
    bool ipv4 = listen_ip(s, ip4, "loopback"), ipv6 = listen_ip(s, ip6, "loopback");
    g_object_unref(ip4);
    g_object_unref(ip6);
    if (!ipv4 && !ipv6)
        fail("Cannot bind an InkDNA listener on localhost");
}

static void listen_tailscale(Server *s) {
    struct ifaddrs *interfaces;
    if (getifaddrs(&interfaces)) {
        tui_diagnostic(s->tui, TUI_WARNING, "Cannot find Tailscale addresses (%s)", g_strerror(errno));
        return;
    }
    static const uint8_t tail6[] = {0xfd, 0x7a, 0x11, 0x5c, 0xa1, 0xe0};
    for (const struct ifaddrs *i = interfaces; i; i = i->ifa_next) {
        if (!i->ifa_addr || !(i->ifa_flags & IFF_UP) || strcmp(i->ifa_name, "tailscale0"))
            continue;
        GInetAddress *ip = nullptr;
        if (i->ifa_addr->sa_family == AF_INET) {
            const uint8_t *addr = (const uint8_t *)&((struct sockaddr_in *)i->ifa_addr)->sin_addr;
            if (addr[0] == 100 && (addr[1] & 0xc0) == 0x40)
                ip = g_inet_address_new_from_bytes(addr, G_SOCKET_FAMILY_IPV4);
        } else if (i->ifa_addr->sa_family == AF_INET6) {
            const uint8_t *addr = ((struct sockaddr_in6 *)i->ifa_addr)->sin6_addr.s6_addr;
            if (!memcmp(addr, tail6, sizeof tail6))
                ip = g_inet_address_new_from_bytes(addr, G_SOCKET_FAMILY_IPV6);
        }
        if (ip) {
            listen_ip(s, ip, i->ifa_name);
            g_object_unref(ip);
        }
    }
    freeifaddrs(interfaces);
}

static gboolean tick(gpointer context) {
    Server *s = context;
    Job *job = s->active;
    bool timed_out = job && job->pending_chunk && monotonic_seconds() - job->last_write > write_timeout;
    if (job && (disconnected(job) || timed_out)) {
        if (timed_out)
            tui_diagnostic(s->tui, TUI_WARNING, "Request %llu timed out writing a streamed reply",
                           (unsigned long long)s->next_id);
        abort_connection(job);
        job_active_close(s);
        schedule(s);
    }
    for (GList *it = s->queue.head, *next; it; it = next) {
        next = it->next;
        Job *queued = it->data;
        if (disconnected(queued)) {
            g_queue_delete_link(&s->queue, it);
            abort_connection(queued);
            job_close(queued);
        }
    }
    if (s->tui) {
        tui_requests(s->tui, s->served, s->queue.length, s->active != nullptr);
        tui_refresh(s->tui);
    }
    return G_SOURCE_CONTINUE;
}

static gboolean stop_server(gpointer context) {
    g_main_loop_quit(context);
    return G_SOURCE_CONTINUE;
}

void server_run(const Gguf *model, Tokenizer *tokenizer, Tui *tui, ServerOptions options) {
    Server s = {.options = options, .model = model, .tokenizer = tokenizer, .tui = tui,
                .key = g_getenv("INK_API_KEY"), .http = soup_server_new(nullptr, nullptr),
                .loop = g_main_loop_new(nullptr, false), .benchmark = !tui && g_getenv("INK_BENCH_SERVE"),
                .next_id = (uint64_t)g_random_int() << 32};
    if (tui)
        tui_status(tui, "Opening listeners");
    listen_local(&s);
    if (!options.localhost_only)
        listen_tailscale(&s);

    if (!tui) {
        GSList *uris = soup_server_get_uris(s.http);
        for (GSList *it = uris; it; it = it->next) {
            char *address = g_uri_to_string(it->data);
            fprintf(stderr, "Listening on %s\n", address);
            g_free(address);
        }
        g_slist_free_full(uris, (GDestroyNotify)g_uri_unref);
    }
    soup_server_add_early_handler(s.http, nullptr, early, &s, nullptr);
    soup_server_add_handler(s.http, nullptr, request, &s, nullptr);

    load_engine(&s);
    s.logits = g_new(float, engine_vocab(s.engine));
    if (!tui)
        fprintf(stderr, "InkDNA API ready (%s)\n", INK_API_MODEL);
    guint sigint = g_unix_signal_add(SIGINT, stop_server, s.loop);
    guint sigterm = g_unix_signal_add(SIGTERM, stop_server, s.loop);
    guint timer = g_timeout_add(150, tick, &s);
    g_main_loop_run(s.loop);

    g_source_remove(timer);
    g_source_remove(sigterm);
    g_source_remove(sigint);
    if (s.idle)
        g_source_remove(s.idle);
    if (s.active)
        job_active_close(&s);
    while (!g_queue_is_empty(&s.queue))
        job_close(g_queue_pop_head(&s.queue));
    soup_server_disconnect(s.http);
    g_object_unref(s.http);
    g_main_loop_unref(s.loop);
    g_free(s.logits);
    engine_close(s.engine);
}
