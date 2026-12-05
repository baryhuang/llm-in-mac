#define _POSIX_C_SOURCE 200809L
/* Qwen byte-level BPE, decode only: vocab.json (token -> id, GPT-2 byte-to-unicode alphabet) plus the added tokens
 * of tokenizer_config.json (ids >= 151643, all special: skipped in text). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qwen3_asr.h"

struct q3_tok { char **piece; int *len; int n; };

static char *slurp(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    fclose(f); b[n] = 0; if (size) *size = n;
    return b;
}
/* JSON string at p (after the opening quote) -> UTF-8 in out; returns pointer after the closing quote */
static const char *json_str(const char *p, char *out, int *olen)
{
    int n = 0;
    while (*p && *p != '"') {
        unsigned cp;
        if (*p == '\\') {
            ++p;
            switch (*p) {
            case 'n': cp = '\n'; ++p; break; case 't': cp = '\t'; ++p; break; case 'r': cp = '\r'; ++p; break;
            case 'b': cp = '\b'; ++p; break; case 'f': cp = '\f'; ++p; break;
            case 'u': {
                cp = (unsigned)strtoul((char[]){p[1], p[2], p[3], p[4], 0}, NULL, 16); p += 5;
                if (cp >= 0xD800 && cp < 0xDC00 && p[0] == '\\' && p[1] == 'u') {
                    unsigned lo = (unsigned)strtoul((char[]){p[2], p[3], p[4], p[5], 0}, NULL, 16); p += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                break;
            }
            default: cp = (unsigned char)*p++; break;
            }
            if (cp < 0x80) out[n++] = (char)cp;
            else if (cp < 0x800) { out[n++] = 0xC0 | (cp >> 6); out[n++] = 0x80 | (cp & 63); }
            else if (cp < 0x10000) { out[n++] = 0xE0 | (cp >> 12); out[n++] = 0x80 | ((cp >> 6) & 63); out[n++] = 0x80 | (cp & 63); }
            else { out[n++] = 0xF0 | (cp >> 18); out[n++] = 0x80 | ((cp >> 12) & 63); out[n++] = 0x80 | ((cp >> 6) & 63); out[n++] = 0x80 | (cp & 63); }
        } else out[n++] = *p++;
    }
    out[n] = 0; *olen = n;
    return *p == '"' ? p + 1 : p;
}
/* GPT-2 bytes_to_unicode, inverted: code point -> byte (or -1) */
static int byte_of[512];
static void init_bytes(void)
{
    for (int i = 0; i < 512; ++i) byte_of[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        int printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if (printable) byte_of[b] = b; else byte_of[256 + n++] = b;
    }
}
static int decode_piece(const char *u, int ulen, char *out)   /* unicode alphabet -> raw bytes */
{
    int n = 0;
    for (int i = 0; i < ulen;) {
        unsigned c = (unsigned char)u[i];
        unsigned cp; int k;
        if (c < 0x80) { cp = c; k = 1; } else if ((c >> 5) == 6) { cp = ((c & 31) << 6) | (u[i + 1] & 63); k = 2; }
        else if ((c >> 4) == 14) { cp = ((c & 15) << 12) | ((u[i + 1] & 63) << 6) | (u[i + 2] & 63); k = 3; }
        else { cp = 0; k = 4; }
        i += k;
        if (cp < 512 && byte_of[cp] >= 0) out[n++] = (char)byte_of[cp];
    }
    return n;
}

q3_tok *q3_tok_load(const char *dir)
{
    char path[1024]; snprintf(path, sizeof path, "%s/vocab.json", dir);
    char *j = slurp(path, NULL); if (!j) { fprintf(stderr, "[qwen3] cannot read %s\n", path); return NULL; }
    init_bytes();
    q3_tok *t = calloc(1, sizeof *t); t->n = 152064;
    t->piece = calloc(t->n, sizeof(char *)); t->len = calloc(t->n, sizeof(int));
    char key[1024], raw[1024]; int kl;
    for (const char *p = strchr(j, '{') + 1; (p = strchr(p, '"'));) {
        p = json_str(p + 1, key, &kl);
        p = strchr(p, ':') + 1;
        int id = (int)strtol(p, (char **)&p, 10);
        if (id >= 0 && id < t->n) { int n = decode_piece(key, kl, raw); t->piece[id] = malloc(n + 1); memcpy(t->piece[id], raw, n); t->len[id] = n; }
    }
    free(j);
    return t;
}
void q3_tok_free(q3_tok *t)
{
    if (!t) return;
    for (int i = 0; i < t->n; ++i) free(t->piece[i]);
    free(t->piece); free(t->len); free(t);
}
static char *join(const q3_tok *t, const int *ids, int n)
{
    size_t cap = 16; for (int i = 0; i < n; ++i) if (ids[i] >= 0 && ids[i] < t->n) cap += t->len[ids[i]];
    char *s = malloc(cap); size_t k = 0;
    for (int i = 0; i < n; ++i) {
        int id = ids[i];
        if (id < 0 || id >= t->n || id >= 151643 || !t->piece[id]) continue;   /* special tokens are not text */
        memcpy(s + k, t->piece[id], t->len[id]); k += t->len[id];
    }
    s[k] = 0;
    return s;
}
static char *trim(char *s)
{
    char *a = s; while (*a == ' ' || *a == '\n' || *a == '\t') ++a;
    size_t n = strlen(a); while (n && (a[n - 1] == ' ' || a[n - 1] == '\n' || a[n - 1] == '\t')) --n;
    char *r = malloc(n + 1); memcpy(r, a, n); r[n] = 0; free(s);
    return r;
}
void q3_tok_decode(const q3_tok *t, const int *ids, int n, char **lang, char **text)
{
    int split = -1;
    for (int i = 0; i < n; ++i) if (ids[i] == Q3_ASR_TEXT) { split = i; break; }
    if (split < 0) { *lang = calloc(1, 1); *text = trim(join(t, ids, n)); return; }
    char *head = trim(join(t, ids, split));
    const char *l = !strncmp(head, "language ", 9) ? head + 9 : head;
    *lang = strdup(strcmp(l, "None") ? l : "");
    free(head);
    *text = trim(join(t, ids + split + 1, n - split - 1));
}
