#include "model.h"

#include <curl/curl.h>
#include <openssl/evp.h>

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MODEL_FILE "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
#define MODEL_PART "." MODEL_FILE ".part"

static const uint64_t model_size = UINT64_C(11425259648);
static const char model_sha256[] = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb";
static const char model_url[] =
    "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/"
    "fd4373458329aca8f2e34bf05249c010fc5ccd19/" MODEL_FILE;

typedef struct {
    ModelProgress progress;
    void *context;
    FILE *out;
    EVP_MD_CTX *hash;
    uint64_t received;
    const char *error;
} Transfer;

typedef struct {
    int last_percent;
    const char *phase;
} TextProgress;

static bool text_progress(void *context, const char *phase, uint64_t received, uint64_t total) {
    TextProgress *text = context;
    if (!text->phase || strcmp(text->phase, phase)) {
        fprintf(stderr, "%s %s\n", phase, MODEL_FILE);
        text->phase = phase;
        text->last_percent = -1;
    }
    if (total) {
        int percent = (int)(100 * received / total);
        if (percent >= text->last_percent + 5 || text->last_percent < 0 || percent == 100) {
            if (percent != text->last_percent)
                fprintf(stderr, "%3d%% (%.2f / %.2f GiB)\n", percent, received / 0x1p30, total / 0x1p30);
            text->last_percent = percent;
        }
    }
    return true;
}

static size_t write_model(char *data, size_t size, size_t count, void *context) {
    Transfer *transfer = context;
    size_t bytes = size * count;
    if (bytes > model_size - transfer->received) {
        transfer->error = "Response exceeds the expected model size";
        return 0;
    }
    if (fwrite(data, 1, bytes, transfer->out) != bytes) {
        transfer->error = "Cannot write the partial model";
        return 0;
    }
    if (EVP_DigestUpdate(transfer->hash, data, bytes) != 1) {
        transfer->error = "Cannot hash the downloaded model";
        return 0;
    }
    transfer->received += bytes;
    return bytes;
}

static int download_progress(void *context, curl_off_t total, curl_off_t received, curl_off_t up_total,
                             curl_off_t uploaded) {
    (void)total;
    (void)received;
    (void)up_total;
    (void)uploaded;
    Transfer *transfer = context;
    return !transfer->progress(transfer->context, "Downloading model", transfer->received, model_size);
}

static bool valid_hash(EVP_MD_CTX *hash) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned size;
    if (EVP_DigestFinal_ex(hash, digest, &size) != 1 || size != 32)
        return false;
    char hex[65];
    for (unsigned i = 0; i < size; ++i)
        snprintf(hex + 2 * i, 3, "%02x", (unsigned)digest[i]);
    return strcmp(hex, model_sha256) == 0;
}

static void fetch_model(int directory, ModelProgress progress, void *context) {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK)
        fail("Cannot initialize libcurl");
    CURL *curl = curl_easy_init();
    EVP_MD_CTX *hash = EVP_MD_CTX_new();
    if (!curl || !hash || EVP_DigestInit_ex(hash, EVP_sha256(), nullptr) != 1)
        fail("Cannot initialize model download");

    Transfer transfer = {.progress = progress, .context = context, .hash = hash};
    char curl_error[CURL_ERROR_SIZE] = {};
#define SET(option, value) (curl_easy_setopt(curl, CURLOPT_##option, value) != CURLE_OK)
    if (SET(URL, model_url) || SET(FOLLOWLOCATION, 1L) || SET(MAXREDIRS, 10L) ||
        SET(PROTOCOLS_STR, "https") || SET(REDIR_PROTOCOLS_STR, "https") ||
        SET(FAILONERROR, 1L) || SET(CONNECTTIMEOUT, 30L) || SET(LOW_SPEED_LIMIT, 1L) ||
        SET(LOW_SPEED_TIME, 60L) || SET(MAXFILESIZE_LARGE, (curl_off_t)model_size) ||
        SET(ERRORBUFFER, curl_error) || SET(WRITEFUNCTION, write_model) || SET(WRITEDATA, &transfer) ||
        SET(NOPROGRESS, 0L) || SET(XFERINFOFUNCTION, download_progress) || SET(XFERINFODATA, &transfer))
        fail("Cannot configure model download");
#undef SET
    if (unlinkat(directory, MODEL_PART, 0) && errno != ENOENT)
        fail("Cannot remove stale model download: %s", strerror(errno));
    int fd = openat(directory, MODEL_PART, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0)
        fail("Cannot create temporary model file: %s", strerror(errno));
    transfer.out = fdopen(fd, "wb");
    if (!transfer.out) {
        unlinkat(directory, MODEL_PART, 0);
        fail("Cannot open temporary model stream");
    }

    const char *error = nullptr;
    if (!progress(context, "Downloading model", 0, model_size))
        error = "Model download cancelled";
    else {
        CURLcode status = curl_easy_perform(curl);
        if (status == CURLE_ABORTED_BY_CALLBACK)
            error = "Model download cancelled";
        else if (status != CURLE_OK)
            error = transfer.error ? transfer.error : *curl_error ? curl_error : curl_easy_strerror(status);
        else if (transfer.received != model_size)
            error = "Downloaded model has an unexpected size";
        else if (!progress(context, "Downloading model", model_size, model_size) ||
                 !progress(context, "Verifying model", 0, 0))
            error = "Model download cancelled";
        else if (!valid_hash(hash))
            error = "Downloaded model failed SHA-256 verification";
        else if (fflush(transfer.out) || fsync(fd))
            error = "Cannot save the verified model";
    }
    if (fclose(transfer.out) && !error)
        error = "Cannot close the verified model";
    if (!error && linkat(directory, MODEL_PART, directory, MODEL_FILE, 0) && errno != EEXIST)
        error = "Cannot install the verified model";
    if (unlinkat(directory, MODEL_PART, 0) && !error)
        error = "Cannot remove the temporary model name";

    curl_easy_cleanup(curl);
    EVP_MD_CTX_free(hash);
    curl_global_cleanup();
    if (error)
        fail("%s", error);
}

static bool model_exists(const char *path) {
    struct stat info;
    if (stat(path, &info) == 0) {
        if (!S_ISREG(info.st_mode))
            fail("Model path is not a regular file: %s", path);
        return true;
    }
    if (errno != ENOENT)
        fail("Cannot inspect model %s: %s", path, strerror(errno));
    if (lstat(path, &info) == 0)
        fail("Default model path is a dangling link: %s", path);
    if (errno != ENOENT)
        fail("Cannot inspect model %s: %s", path, strerror(errno));
    return false;
}

static void lock_directory(int directory, ModelProgress progress, void *context) {
    const struct timespec interval = {.tv_nsec = 250000000};
    while (flock(directory, LOCK_EX | LOCK_NB)) {
        if (errno != EWOULDBLOCK && errno != EINTR)
            fail("Cannot lock the model directory: %s", strerror(errno));
        if (!progress(context, "Waiting for another model download", 0, 0))
            fail("Model download cancelled");
        nanosleep(&interval, nullptr);
    }
}

char *default_model_path(ModelProgress progress, void *context) {
    const char *home = getenv("HOME");
    if (!home || !*home)
        fail("HOME is unset. Pass --model PATH or set INK_MODEL");
    char *path, *directory;
    if (asprintf(&directory, "%s/.models", home) < 0 ||
        asprintf(&path, "%s/" MODEL_FILE, directory) < 0)
        fail("Cannot build the default model path");
    if (!model_exists(path)) {
        if (mkdir(directory, 0700) && errno != EEXIST)
            fail("Cannot create model directory %s: %s", directory, strerror(errno));
        int fd = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd < 0)
            fail("Cannot open model directory %s: %s", directory, strerror(errno));

        TextProgress text = {.last_percent = -1};
        if (!progress) {
            progress = text_progress;
            context = &text;
        }
        lock_directory(fd, progress, context);
        if (!model_exists(path))
            fetch_model(fd, progress, context);
        close(fd);
        if (!model_exists(path))
            fail("Cannot find the installed model at %s", path);
    }
    free(directory);
    return path;
}
