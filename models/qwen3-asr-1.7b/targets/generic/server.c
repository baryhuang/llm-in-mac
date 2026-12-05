/*
 * qwen3-asr-server: Qwen3-ASR-1.7B (8-bit) + Community-1 speaker diarization behind an OpenAI-style
 * transcription API. The model itself is behind the q3_* interface of qwen3_asr.h.
 *
 *   GET  /health                      {"status":"ok","model":"Qwen3-ASR-1.7B-8bit"}
 *   POST /v1/audio/transcriptions     multipart `file` = mono 16 kHz WAV (PCM16 or IMA ADPCM, <= 300 s) -> diarized_json
 *
 *   1. speaker turns: the Community-1 diarization, exclusive intervals; same-speaker intervals joined
 *      across gaps <= 1.5 s into turns of at most 30 s;
 *   2. each turn (padded 0.25 s, at least 1 s) transcribed by Qwen3-ASR, eight at a time, language left to the
 *      model;
 *   3. repairs: a turn with Chinese/Japanese/Korean script is decoded again in the clip's main language and any
 *      CJK left is dropped (QWEN_ALLOW_CJK=1 keeps it); a phrase of 1-8 words repeated more than 4 times in a row
 *      is cut to 4; max new tokens 12 per second of turn + 48.
 *
 *   qwen3-asr-server MODEL_DIR PORT [HOST]          serve (WHISPER_DIARIZATION_MODELS = checkpoint dir)
 *   qwen3-asr-server MODEL_DIR --wav FILE.wav        one file, the response JSON on stdout
 *   qwen3-asr-server MODEL_DIR --test REF_DIR        compare with tensors dumped from the reference model
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <pthread.h>
#include <ctype.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdarg.h>
#include <sys/time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include "qwen3_asr.h"
#include "pipeline.h"

#define SR 16000
#define MAX_SECONDS 300.0
static double JOIN_GAP = 1.5, MAX_TURN = 30.0, PAD = 0.25, MIN_CROP = 1.0;
static int MAX_REPEAT = 4, ALLOW_CJK = 0;
static const char *MODEL_NAME = "Qwen3-ASR-1.7B-8bit";
static q3_model *M; static q3_tok *T; static const char *DIAR_DIR;
/* Each connection is read by its own thread, so the next clip's upload arrives while the current one is on the
 * GPU; transcription itself holds ENGINE (one clip at a time). */
static pthread_mutex_t ENGINE = PTHREAD_MUTEX_INITIALIZER;

static const struct { const char *name; int ids[6]; } LANGS[] = {
    {"Chinese", {11528, 8453, 151704, -1}}, {"English", {11528, 6364, 151704, -1}},
    {"Cantonese", {11528, 72366, 2367, 151704, -1}}, {"Arabic", {11528, 34117, 151704, -1}},
    {"German", {11528, 5938, 151704, -1}}, {"French", {11528, 8585, 151704, -1}},
    {"Spanish", {11528, 15154, 151704, -1}}, {"Portuguese", {11528, 42188, 151704, -1}},
    {"Indonesian", {11528, 58829, 151704, -1}}, {"Italian", {11528, 14811, 151704, -1}},
    {"Korean", {11528, 16134, 151704, -1}}, {"Russian", {11528, 8522, 151704, -1}},
    {"Thai", {11528, 26392, 151704, -1}}, {"Vietnamese", {11528, 48477, 151704, -1}},
    {"Japanese", {11528, 10769, 151704, -1}}, {"Turkish", {11528, 23734, 151704, -1}},
    {"Hindi", {11528, 43980, 151704, -1}}, {"Malay", {11528, 79140, 151704, -1}},
    {"Dutch", {11528, 23234, 151704, -1}}, {"Swedish", {11528, 30109, 151704, -1}},
    {"Danish", {11528, 43680, 151704, -1}}, {"Finnish", {11528, 57853, 151704, -1}},
    {"Polish", {11528, 31984, 151704, -1}}, {"Czech", {11528, 33150, 151704, -1}},
    {"Filipino", {11528, 62417, 151704, -1}}, {"Persian", {11528, 49861, 151704, -1}},
    {"Greek", {11528, 17860, 151704, -1}}, {"Romanian", {11528, 73597, 151704, -1}},
    {"Hungarian", {11528, 56769, 151704, -1}}, {"Macedonian", {11528, 56452, 75491, 151704, -1}}};
#define NLANG (int)(sizeof LANGS / sizeof LANGS[0])

static void logf_(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void logf_(const char *fmt, ...)
{
    time_t t = time(NULL); char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t));
    fprintf(stderr, "%s ", ts);
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
    fputc('\n', stderr);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* ---------------------------------------------------------------- text repairs */
static int is_cjk(unsigned cp)
{
    return (cp >= 0x3040 && cp <= 0x30ff) || (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x4e00 && cp <= 0x9fff) ||
           (cp >= 0xac00 && cp <= 0xd7af) || (cp >= 0xff00 && cp <= 0xffef) || (cp >= 0x3000 && cp <= 0x303f);
}
static int utf8_next(const char *s, unsigned *cp)
{
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c >> 5) == 6 && s[1]) { *cp = ((c & 31) << 6) | (s[1] & 63); return 2; }
    if ((c >> 4) == 14 && s[1] && s[2]) { *cp = ((c & 15) << 12) | ((s[1] & 63) << 6) | (s[2] & 63); return 3; }
    if (s[1] && s[2] && s[3]) { *cp = ((c & 7) << 18) | ((s[1] & 63) << 12) | ((s[2] & 63) << 6) | (s[3] & 63); return 4; }
    *cp = c; return 1;
}
static int has_cjk(const char *s) { unsigned cp; for (int k; *s; s += k) { k = utf8_next(s, &cp); if (is_cjk(cp)) return 1; } return 0; }
static char *strip_cjk(const char *s)   /* CJK -> space, then spaces collapsed */
{
    char *o = malloc(strlen(s) + 1); size_t n = 0; int sp = 1; unsigned cp;
    for (int k; *s; s += k) {
        k = utf8_next(s, &cp);
        if (is_cjk(cp) || cp == ' ' || cp == '\t' || cp == '\n') { if (!sp) { o[n++] = ' '; sp = 1; } continue; }
        memcpy(o + n, s, k); n += k; sp = 0;
    }
    while (n && o[n - 1] == ' ') --n;
    o[n] = 0;
    return o;
}
/* a phrase of 1..8 words repeated more than MAX_REPEAT times in a row -> MAX_REPEAT times (words compared without
 * case and edge punctuation) */
static void word_key(const char *w, size_t len, char *out)
{
    size_t a = 0, b = len, n = 0;
    while (a < b && ispunct((unsigned char)w[a])) ++a;
    while (b > a && ispunct((unsigned char)w[b - 1])) --b;
    for (size_t i = a; i < b && n < 63; ++i) out[n++] = (char)tolower((unsigned char)w[i]);
    out[n] = 0;
}
static char *collapse_loops(const char *s)
{
    size_t cap = 64, nw = 0; const char **ws = malloc(cap * sizeof *ws); size_t *wl = malloc(cap * sizeof *wl);
    for (const char *p = s; *p;) {
        while (*p == ' ') ++p; if (!*p) break;
        const char *q = p; while (*q && *q != ' ') ++q;
        if (nw == cap) { cap *= 2; ws = realloc(ws, cap * sizeof *ws); wl = realloc(wl, cap * sizeof *wl); }
        ws[nw] = p; wl[nw++] = q - p; p = q;
    }
    char (*key)[64] = malloc((nw + 1) * 64);
    for (size_t i = 0; i < nw; ++i) word_key(ws[i], wl[i], key[i]);
    unsigned char *keep = malloc(nw + 1); memset(keep, 1, nw + 1);
    for (int n = 1; n <= 8; ++n) {
        for (size_t i = 0; i + n <= nw;) {
            if (!keep[i]) { ++i; continue; }
            size_t reps = 1;
            for (;;) {
                size_t j = i + reps * n; int same = j + n <= nw;
                for (int k = 0; same && k < n; ++k) same = keep[j + k] && !strcmp(key[i + k], key[j + k]);
                if (!same) break;
                ++reps;
            }
            if (reps > (size_t)MAX_REPEAT) {
                for (size_t j = i + (size_t)MAX_REPEAT * n; j < i + reps * n; ++j) keep[j] = 0;
                i += reps * n;
            } else ++i;
        }
    }
    char *o = malloc(strlen(s) + 1); size_t len = 0;
    for (size_t i = 0; i < nw; ++i) if (keep[i]) { if (len) o[len++] = ' '; memcpy(o + len, ws[i], wl[i]); len += wl[i]; }
    o[len] = 0;
    free(ws); free(wl); free(key); free(keep);
    return o;
}

/* ---------------------------------------------------------------- pipeline */
typedef struct { double start, end; int speaker; char *text; char *lang; double a, b; } Turn;

static int cmp_iv(const void *x, const void *y)
{
    const diar_interval *a = x, *b = y;
    return a->start < b->start ? -1 : a->start > b->start;
}
static int make_turns(const float *audio, size_t samples, Turn **out)
{
    double dur = (double)samples / SR;
    diar_result r; memset(&r, 0, sizeof r);
    size_t ds = samples > (size_t)(MAX_SECONDS * SR) ? (size_t)(MAX_SECONDS * SR) : samples;
    int n = 0; Turn *t = NULL;
    if (diar_run(DIAR_DIR, audio, ds, 0, &r, NULL, NULL) == 0) {
        qsort(r.exclusive, r.exclusive_count, sizeof *r.exclusive, cmp_iv);
        t = calloc(r.exclusive_count + 1, sizeof *t);
        for (size_t i = 0; i < r.exclusive_count; ++i) {
            double s = fmax(0.0, r.exclusive[i].start), e = fmin(dur, r.exclusive[i].end);
            if (e - s < 0.05) continue;
            if (n && t[n - 1].speaker == r.exclusive[i].speaker && s - t[n - 1].end <= JOIN_GAP && e - t[n - 1].start <= MAX_TURN)
                t[n - 1].end = e;
            else t[n++] = (Turn){s, e, r.exclusive[i].speaker, NULL, NULL, 0, 0};
        }
        diar_result_free(&r);
    } else {
        logf_("diarization failed; one turn per 30 s");
        t = calloc((size_t)(dur / MAX_TURN) + 2, sizeof *t);
        for (double s = 0; s < dur; s += MAX_TURN) t[n++] = (Turn){s, fmin(dur, s + MAX_TURN), 0, NULL, NULL, 0, 0};
    }
    for (int i = 1; i < n; ++i) if (t[i].start < t[i - 1].end) t[i].start = t[i - 1].end;
    int k = 0;
    for (int i = 0; i < n; ++i) if (t[i].end - t[i].start >= 0.05) t[k++] = t[i];
    *out = t;
    return k;
}
static int asr_turns(const float *audio, size_t samples, Turn *t, int n, const int *force_ids, const int *which)
{
    double dur = (double)samples / SR;
    const float **a = calloc(n, sizeof *a); size_t *len = calloc(n, sizeof *len);
    const int **force = calloc(n, sizeof *force); int *mx = calloc(n, sizeof *mx), *idx = calloc(n, sizeof *idx), m = 0;
    for (int i = 0; i < n; ++i) {
        if (which && !which[i]) continue;
        double s = fmax(0.0, t[i].start - PAD), e = fmin(dur, t[i].end + PAD);
        if (e - s < MIN_CROP) { double x = (MIN_CROP - (e - s)) / 2; s = fmax(0.0, s - x); e = fmin(dur, e + x); }
        if (e - s > MAX_TURN + 2 * PAD) e = s + MAX_TURN + 2 * PAD;
        t[i].a = s; t[i].b = e;
        a[m] = audio + (size_t)(s * SR); len[m] = (size_t)((e - s) * SR); force[m] = force_ids;
        mx[m] = (int)(12 * (e - s)) + 48; idx[m++] = i;
    }
    /* similar lengths decode together: a batch steps until its longest turn is done */
    for (int i = 1; i < m; ++i)
        for (int j = i; j > 0 && len[j] > len[j - 1]; --j) {
            const float *ta = a[j]; a[j] = a[j - 1]; a[j - 1] = ta; size_t tl = len[j]; len[j] = len[j - 1]; len[j - 1] = tl;
            int tm = mx[j]; mx[j] = mx[j - 1]; mx[j - 1] = tm; int ti = idx[j]; idx[j] = idx[j - 1]; idx[j - 1] = ti;
        }
    int **tok = calloc(m ? m : 1, sizeof *tok), *cnt = calloc(m ? m : 1, sizeof *cnt), rc = 0;
    if (m && q3_transcribe(M, m, a, len, force, mx, tok, cnt)) rc = -1;
    for (int j = 0; j < m && !rc; ++j) {
        char *lang, *text; q3_tok_decode(T, tok[j], cnt[j], &lang, &text);
        Turn *x = &t[idx[j]];
        free(x->text); x->text = collapse_loops(text); free(text);
        if (!force_ids) { free(x->lang); x->lang = lang; } else free(lang);
        free(tok[j]);
    }
    free(a); free(len); free(force); free(mx); free(idx); free(tok); free(cnt);
    return rc;
}

static void jstr(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
        else if (c == '\n') fputs("\\n", f); else if (c == '\r') fputs("\\r", f); else if (c == '\t') fputs("\\t", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c); else fputc(c, f);
    }
    fputc('"', f);
}
/* the whole response; NULL on failure */
static char *transcribe_json(const int16_t *pcm, size_t samples, const char **err)
{
    double t0 = now(), dur = (double)samples / SR;
    float *audio = malloc(samples * sizeof(float));
    for (size_t i = 0; i < samples; ++i) audio[i] = pcm[i] / 32768.0f;
    Turn *t; int n = make_turns(audio, samples, &t);
    double t1 = now();
    if (asr_turns(audio, samples, t, n, NULL, NULL)) { *err = "inference_error"; free(audio); free(t); return NULL; }
    if (!ALLOW_CJK) {
        int votes[NLANG] = {0}, best = 1, any = 0;
        int *redo = calloc(n ? n : 1, sizeof *redo);
        for (int i = 0; i < n; ++i) {
            if (t[i].text && has_cjk(t[i].text)) { redo[i] = 1; any = 1; continue; }
            if (!t[i].text || !*t[i].text || !t[i].lang) continue;
            for (int l = 0; l < NLANG; ++l) if (!strcmp(t[i].lang, LANGS[l].name)) votes[l]++;
        }
        for (int l = 0; l < NLANG; ++l) if (votes[l] > votes[best]) best = l;
        if (any && asr_turns(audio, samples, t, n, LANGS[best].ids, redo)) { *err = "inference_error"; free(redo); free(audio); free(t); return NULL; }
        for (int i = 0; i < n; ++i) if (redo[i] && t[i].text) { char *s = strip_cjk(t[i].text); free(t[i].text); t[i].text = s; }
        free(redo);
    }
    char *buf = NULL; size_t blen = 0; FILE *f = open_memstream(&buf, &blen);
    char *body = NULL; size_t bodylen = 0; FILE *full = open_memstream(&body, &bodylen);
    int segs = 0;
    fprintf(f, "\"segments\":[");
    for (int i = 0; i < n; ++i) {
        if (!t[i].text || !*t[i].text) continue;
        char *piece = malloc(strlen(t[i].text) + 2); sprintf(piece, "%s%s", segs ? " " : "", t[i].text);
        if (segs) fputc(',', f);
        fprintf(f, "{\"id\":\"seg_%03d\",\"type\":\"transcript.text.segment\",\"start\":%.6f,\"end\":%.6f,\"speaker\":\"SPEAKER_%02d\",\"text\":",
                segs + 1, t[i].start, t[i].end, t[i].speaker);
        jstr(f, piece);
        fputc('}', f);
        fputs(piece, full);
        free(piece); ++segs;
    }
    fputc(']', f); fclose(f); fclose(full);
    char *out = NULL; size_t olen = 0; FILE *o = open_memstream(&out, &olen);
    fprintf(o, "{\"task\":\"transcribe\",\"model\":"); jstr(o, MODEL_NAME);
    /* the engine's own time for this clip: no upload, no wait for the GPU (2026-12-01) */
    fprintf(o, ",\"timing\":{\"inference_s\":%.3f,\"diarization_s\":%.3f}", now() - t0, t1 - t0);
    fprintf(o, ",\"duration\":%.6f,\"text\":", dur); jstr(o, body);
    fprintf(o, ",%s,\"usage\":{\"type\":\"duration\",\"seconds\":%.6f}}", buf, dur);
    fclose(o);
    logf_("%.1fs audio -> %d segments in %.1fs (diarization %.1fs)", dur, segs, now() - t0, t1 - t0);
    for (int i = 0; i < n; ++i) { free(t[i].text); free(t[i].lang); }
    free(t); free(audio); free(buf); free(body);
    return out;
}

/* ---------------------------------------------------------------- WAV and HTTP */
/* IMA ADPCM (WAVE format 0x11, mono): 4-byte block header (first sample, step index), then 4-bit codes, low nibble
 * first. A quarter the size of PCM16. Decoded exactly as ffmpeg decodes it. */
static const int IMA_STEP[89] = {7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60,
    66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598,
    658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026,
    4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385,
    24623, 27086, 29794, 32767};
static const int IMA_INDEX[16] = {-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8};
static size_t ima_decode(const unsigned char *d, size_t n, unsigned align, int16_t *out, size_t cap)
{
    size_t k = 0;
    for (size_t off = 0; off + 4 <= n && k < cap; off += align) {
        size_t end = off + align < n ? off + align : n;
        int pred = (int16_t)(d[off] | d[off + 1] << 8), idx = d[off + 2];
        if (idx > 88) idx = 88;
        out[k++] = (int16_t)pred;
        for (size_t i = off + 4; i < end && k < cap; ++i)
            for (int h = 0; h < 2 && k < cap; ++h) {
                /* ffmpeg's arithmetic (adpcm_ima_expand_nibble, shift 3), not the reference's shift-and-add, so the
                 * samples match an ffmpeg decode bit for bit */
                int code = h ? d[i] >> 4 : d[i] & 15, step = IMA_STEP[idx], diff = ((2 * (code & 7) + 1) * step) >> 3;
                pred += (code & 8) ? -diff : diff;
                if (pred > 32767) pred = 32767; else if (pred < -32768) pred = -32768;
                idx += IMA_INDEX[code]; if (idx < 0) idx = 0; else if (idx > 88) idx = 88;
                out[k++] = (int16_t)pred;
            }
    }
    return k;
}
/* mono 16 kHz WAV, PCM16 or IMA ADPCM -> malloc'd PCM16 (ADPCM trimmed to the fact chunk's sample count) */
static int parse_wav_ex(const unsigned char *d, size_t n, int16_t **pcm, size_t *samples, int trim);
static int parse_wav(const unsigned char *d, size_t n, int16_t **pcm, size_t *samples) { return parse_wav_ex(d, n, pcm, samples, 1); }
static int parse_wav_ex(const unsigned char *d, size_t n, int16_t **pcm, size_t *samples, int trim)
{
    if (n < 12 || memcmp(d, "RIFF", 4) || memcmp(d + 8, "WAVE", 4)) return -1;
    uint16_t af = 0, ch = 0, bits = 0, align = 0; uint32_t rate = 0, fact = 0; int have_fmt = 0;
    for (size_t p = 12; p + 8 <= n;) {
        uint32_t sz; memcpy(&sz, d + p + 4, 4);
        if (!memcmp(d + p, "fmt ", 4) && sz >= 16) {
            memcpy(&af, d + p + 8, 2); memcpy(&ch, d + p + 10, 2); memcpy(&rate, d + p + 12, 4);
            memcpy(&align, d + p + 20, 2); memcpy(&bits, d + p + 22, 2); have_fmt = 1;
        } else if (!memcmp(d + p, "fact", 4) && sz >= 4) {
            memcpy(&fact, d + p + 8, 4);
        } else if (!memcmp(d + p, "data", 4)) {
            if (!have_fmt || ch != 1 || rate != SR) return -1;
            size_t len = sz; if (p + 8 + len > n) len = n - p - 8;
            const unsigned char *data = d + p + 8;
            if (af == 1 && bits == 16) {
                *samples = len / 2; *pcm = malloc(*samples * 2 + 2); memcpy(*pcm, data, *samples * 2);
                return 0;
            }
            if (af == 0x11 && bits == 4 && align > 4) {
                size_t per = (size_t)(align - 4) * 2 + 1, blocks = (len + align - 1) / align, cap = blocks * per;
                *pcm = malloc(cap * 2 + 2);
                size_t got = ima_decode(data, len, align, *pcm, cap);
                *samples = trim && fact && fact < got ? fact : got;
                return 0;
            }
            return -1;
        }
        p += 8 + sz + (sz & 1);
    }
    return -1;
}
static const unsigned char *memfind(const unsigned char *h, size_t hn, const char *needle, size_t nn)
{
    if (nn > hn) return NULL;
    for (size_t i = 0; i + nn <= hn; ++i) if (h[i] == (unsigned char)needle[0] && !memcmp(h + i, needle, nn)) return h + i;
    return NULL;
}
static void reply(int fd, int code, const char *body)
{
    const char *st = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Internal Server Error";
    char head[256]; int hl = snprintf(head, sizeof head, "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", code, st, strlen(body));
    if (write(fd, head, hl) < 0) return;
    size_t off = 0, n = strlen(body);
    while (off < n) { ssize_t w = write(fd, body + off, n - off); if (w <= 0) break; off += w; }
}
static void handle(int fd)
{
    size_t cap = 1 << 16, n = 0; unsigned char *b = malloc(cap); const unsigned char *he = NULL;
    while (!he) {
        if (n == cap) { cap *= 2; b = realloc(b, cap); }
        ssize_t r = read(fd, b + n, cap - n); if (r <= 0) { free(b); return; }
        n += r; he = memfind(b, n, "\r\n\r\n", 4);
    }
    size_t hlen = he + 4 - b;
    char *head = strndup((char *)b, hlen);
    long clen = 0; char *cl = strcasestr(head, "\r\ncontent-length:"); if (cl) clen = strtol(cl + 17, NULL, 10);
    if (!strncmp(head, "GET /health", 11)) {
        char body[160]; snprintf(body, sizeof body, "{\"status\":\"ok\",\"model\":\"%s\"}", MODEL_NAME);
        reply(fd, 200, body); free(head); free(b); return;
    }
    if (strncmp(head, "POST /v1/audio/transcriptions", 29)) { reply(fd, 404, "{\"error\":{\"code\":\"invalid_value\"}}"); free(head); free(b); return; }
    if (clen <= 0 || clen > 64L * 1024 * 1024) { reply(fd, 400, "{\"error\":{\"code\":\"invalid_value\"}}"); free(head); free(b); return; }
    while (n < hlen + (size_t)clen) {
        if (n == cap) { cap = hlen + clen; b = realloc(b, cap); }
        ssize_t r = read(fd, b + n, cap - n); if (r <= 0) break; n += r;
    }
    const unsigned char *body = b + hlen; size_t blen = n - hlen;
    char *bd = strcasestr(head, "boundary="); const char *err = "invalid_value"; char *json = NULL;
    if (bd) {
        bd += 9; char bnd[200] = "--"; size_t k = 2;
        if (*bd == '"') ++bd;
        while (*bd && *bd != '\r' && *bd != ';' && *bd != '"' && k < sizeof bnd - 1) bnd[k++] = *bd++;
        bnd[k] = 0;
        const unsigned char *p = body, *end = body + blen;
        while ((p = memfind(p, end - p, bnd, k))) {
            p += k; const unsigned char *ph = memfind(p, end - p, "\r\n\r\n", 4); if (!ph) break;
            int isfile = memfind(p, ph - p, "name=\"file\"", 11) != NULL;
            const unsigned char *data = ph + 4, *next = memfind(data, end - data, bnd, k);
            if (!next) break;
            if (isfile) {
                size_t dl = next - data; if (dl >= 2) dl -= 2;   /* CRLF before the boundary */
                int16_t *pcm = NULL; size_t samples = 0;
                if (!parse_wav(data, dl, &pcm, &samples) && samples > 0 && samples <= (size_t)(MAX_SECONDS * SR) + 160) {
                    /* the upload is in; only the GPU work is one at a time */
                    pthread_mutex_lock(&ENGINE);
                    json = transcribe_json(pcm, samples, &err);
                    pthread_mutex_unlock(&ENGINE);
                }
                free(pcm);
                break;
            }
            p = next;
        }
    }
    if (json) reply(fd, 200, json);
    else { char e[96]; snprintf(e, sizeof e, "{\"error\":{\"code\":\"%s\"}}", err); reply(fd, strcmp(err, "invalid_value") ? 500 : 400, e); }
    free(json); free(head); free(b);
}

static void *conn_thread(void *arg) { int fd = (int)(intptr_t)arg; handle(fd); close(fd); return NULL; }

/* ---------------------------------------------------------------- test mode */
static float *read_floats(const char *dir, const char *name, size_t *n)
{
    char p[1024]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *x = malloc(sz); if (fread(x, 1, sz, f) != (size_t)sz) { fclose(f); free(x); return NULL; }
    fclose(f); *n = sz / 4;
    return x;
}
static unsigned char *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *x = malloc(sz); if (fread(x, 1, sz, f) != (size_t)sz) { fclose(f); free(x); return NULL; }
    fclose(f); *n = sz;
    return x;
}
static void compare(const char *what, const float *a, const float *b, size_t n)
{
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; if (fabs(d) > mx) mx = fabs(d); }
    printf("%-10s n=%zu  rel_rms=%.3e  max_abs=%.3e\n", what, n, sqrt(num / (den + 1e-30)), mx);
}
static int test(const char *ref)
{
    char p[1024]; snprintf(p, sizeof p, "%s/clip.wav", ref);
    size_t wn; unsigned char *w = read_file(p, &wn); int16_t *pcm; size_t samples;
    if (!w || parse_wav(w, wn, &pcm, &samples)) { fprintf(stderr, "no %s\n", p); return 1; }
    float *audio = malloc(samples * 4); for (size_t i = 0; i < samples; ++i) audio[i] = pcm[i] / 32768.0f;
    size_t frames, rn; float *mel = q3_debug_mel(M, audio, samples, &frames), *rm = read_floats(ref, "mel.bin", &rn);
    if (rm && rn == 128 * frames) compare("mel", mel, rm, rn); else printf("mel: %zu frames vs reference %zu values\n", frames, rn);
    int nt; float *enc = q3_debug_encoder(M, audio, samples, &nt), *re = read_floats(ref, "enc.bin", &rn);
    if (re && rn == (size_t)nt * 2048) compare("encoder", enc, re, rn); else printf("encoder: %d tokens vs reference %zu values\n", nt, rn);
    float *lg = q3_debug_logits(M, audio, samples), *rl = read_floats(ref, "logits0.bin", &rn);
    if (lg && rl) {
        compare("logits", lg, rl, rn);
        int ba = 0, bb = 0; for (size_t i = 0; i < rn; ++i) { if (lg[i] > lg[ba]) ba = (int)i; if (rl[i] > rl[bb]) bb = (int)i; }
        printf("argmax ours %d, reference %d\n", ba, bb);
    }
    const float *a1[1] = {audio}; const int *f1[1] = {NULL}; int mx1[1] = {300}, *tok[1], cnt[1];
    double t0 = now();
    if (q3_transcribe(M, 1, a1, &samples, f1, mx1, tok, cnt)) return 1;
    char *lang, *text; q3_tok_decode(T, tok[0], cnt[0], &lang, &text);
    printf("decode %.2fs, %d tokens: [%s] %s\n", now() - t0, cnt[0], lang, text);
    size_t rt; float *r8 = read_floats(ref, "tokens8.bin", &rt);   /* int32 ids, read raw */
    if (r8) {
        const int *ids = (const int *)r8; int same = 0;
        for (size_t i = 0; i < rt && (int)i < cnt[0]; ++i) if (ids[i] == tok[0][i]) ++same; else break;
        printf("tokens matching the MLX 8-bit run from the start: %d of %zu (ours %d)\n", same, rt, cnt[0]);
    }
    /* eight copies at once: the batched path must give the same tokens */
    const float *a8[8]; size_t s8[8]; const int *f8[8]; int m8[8], *t8[8], c8[8];
    for (int i = 0; i < 8; ++i) { a8[i] = audio; s8[i] = samples; f8[i] = NULL; m8[i] = 300; }
    t0 = now();
    if (q3_transcribe(M, 8, a8, s8, f8, m8, t8, c8)) return 1;
    int ok = 1; for (int i = 0; i < 8; ++i) ok &= c8[i] == cnt[0] && !memcmp(t8[i], tok[0], cnt[0] * 4);
    { char *l8, *x8; q3_tok_decode(T, t8[0], c8[0], &l8, &x8); printf("batch text: [%s] %s\n", l8, x8); }
    for (int i = 0; i < 8; ++i) free(t8[i]);
    printf("batch of 8: %.2fs, %s\n", now() - t0, ok ? "same tokens" : "DIFFERENT tokens");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL_DIR PORT [HOST] | MODEL_DIR --wav FILE | MODEL_DIR --test REF_DIR\n", argv[0]); return 2; }
    if (!strcmp(argv[1], "--pcm")) {   /* --pcm IN.wav OUT.raw: the WAV decoder alone (checked against libsndfile) */
        size_t n; unsigned char *w = read_file(argv[2], &n); int16_t *pcm; size_t samples;
        if (!w || parse_wav(w, n, &pcm, &samples) || argc < 4) return 1;
        FILE *o = fopen(argv[3], "wb"); fwrite(pcm, 2, samples, o); fclose(o);
        return 0;
    }
    const char *e;
    if ((e = getenv("QWEN_ALLOW_CJK"))) ALLOW_CJK = atoi(e);
    if ((e = getenv("QWEN_MAX_REPEAT"))) MAX_REPEAT = atoi(e);
    if ((e = getenv("QWEN_JOIN_GAP_S"))) JOIN_GAP = atof(e);
    if ((e = getenv("QWEN_MAX_TURN_S"))) MAX_TURN = atof(e);
    if ((e = getenv("QWEN_MODEL_NAME"))) MODEL_NAME = e;
    DIAR_DIR = getenv("WHISPER_DIARIZATION_MODELS");
    double t0 = now();
    if (!(M = q3_load(argv[1])) || !(T = q3_tok_load(argv[1]))) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    logf_("loaded %s in %.1fs", argv[1], now() - t0);
    if (!strcmp(argv[2], "--test") && argc > 3) return test(argv[3]);
    if (!strcmp(argv[2], "--bench")) { q3_bench(M); return 0; }
    if (!DIAR_DIR) { fprintf(stderr, "WHISPER_DIARIZATION_MODELS is not set\n"); return 2; }
    if (!strcmp(argv[2], "--wav") && argc > 3) {
        size_t n; unsigned char *w = read_file(argv[3], &n); int16_t *pcm; size_t samples; const char *err = "";
        if (!w || parse_wav(w, n, &pcm, &samples)) { fprintf(stderr, "not a PCM16 16 kHz mono WAV\n"); return 1; }
        if (samples > (size_t)(MAX_SECONDS * SR)) samples = (size_t)(MAX_SECONDS * SR);
        char *j = transcribe_json(pcm, samples, &err);
        if (!j) { fprintf(stderr, "failed: %s\n", err); return 1; }
        puts(j);
        return 0;
    }
    signal(SIGPIPE, SIG_IGN);
    int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {0}; a.sin_family = AF_INET; a.sin_port = htons(atoi(argv[2]));
    inet_pton(AF_INET, argc > 3 ? argv[3] : "127.0.0.1", &a.sin_addr);
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 16)) { perror("bind"); return 1; }
    logf_("listening on %s:%s", argc > 3 ? argv[3] : "127.0.0.1", argv[2]);
    for (;;) {
        int c = accept(s, NULL, NULL); if (c < 0) continue;
        struct timeval tv = {120, 0}; setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        pthread_t th; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &at, conn_thread, (void *)(intptr_t)c)) { handle(c); close(c); }
        pthread_attr_destroy(&at);
    }
}
