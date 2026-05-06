//===========================================================================
// Lossless JPEG MCU-aligned crop.
//
// Takes a baseline JPEG and emits a smaller baseline JPEG containing only the
// pixels inside an MCU-aligned crop rectangle. Re-encodes coefficients with
// the SAME quantization and Huffman tables as the source — no IDCT, no
// dequantization, no pixel-domain round-trip. Output decodes to the EXACT
// same pixels as the cropped region of the source.
//
// Reference: libjpeg-turbo transupp.c do_crop()
//
// Constraints:
//   - Baseline (SOF0) only. SOF1/SOF2/etc. → fail.
//   - cropX/cropY/cropW/cropH must be MCU-aligned in source pixels.
//     For 4:2:2 (h=2,v=1): mcu = 16x8 src px → cropX,cropW % 16 == 0,
//                                                cropY,cropH % 8  == 0.
//     For 4:2:0 (h=2,v=2): mcu = 16x16 → cropX,cropY,cropW,cropH % 16 == 0.
//     For 4:4:4 (h=1,v=1): mcu = 8x8 → cropX,cropY,cropW,cropH % 8 == 0.
//   - 1-3 components. CMYK (4 comp) → fail.
//   - Output buffer must be large enough; recommend max(srcLen, 64KB).
//
// Why no restart markers in output: a single continuous scan with proper
// outDcPred tracking across emitted MCUs is simpler and equivalent. Source
// restart markers (DRI > 0) are skipped during decode but NOT propagated
// to output (we strip the source DRI marker).
//
// API:
//   int JPEG_losslessCrop(const uint8_t *src, size_t srcLen,
//                         uint8_t *out, size_t outCap,
//                         int cropX, int cropY, int cropW, int cropH,
//                         int *outErr);
//   Returns: bytes written to `out`, or 0 on failure.
//   `outErr` (optional) gets a numeric error code (see LC_ERR_* below).
//===========================================================================

#ifndef JPEG_LOSSLESS_CROP_INL
#define JPEG_LOSSLESS_CROP_INL

#include <stdint.h>
#include <stddef.h>
#include <string.h>

// ---- Error codes --------------------------------------------------------

#define LC_OK                       0
#define LC_ERR_BAD_ARG              1
#define LC_ERR_NOT_JPEG             2
#define LC_ERR_NOT_BASELINE         3
#define LC_ERR_BAD_NUM_COMPS        4
#define LC_ERR_TRUNCATED            5
#define LC_ERR_BAD_MARKER           6
#define LC_ERR_BAD_DHT              7
#define LC_ERR_BAD_DQT              8
#define LC_ERR_BAD_SOF              9
#define LC_ERR_BAD_SOS             10
#define LC_ERR_NOT_MCU_ALIGNED     11
#define LC_ERR_CROP_OOB            12
#define LC_ERR_OUT_OVERFLOW        13
#define LC_ERR_HUFF_DECODE         14
#define LC_ERR_HUFF_ENCODE_MISSING 15
#define LC_ERR_INTERNAL            16

// ---- Static data --------------------------------------------------------

static const uint8_t lc_zigzag[64] = {
    0, 1, 8,16, 9, 2, 3,10,
   17,24,32,25,18,11, 4, 5,
   12,19,26,33,40,48,41,34,
   27,20,13, 6, 7,14,21,28,
   35,42,49,56,57,50,43,36,
   29,22,15,23,30,37,44,51,
   58,59,52,45,38,31,39,46,
   53,60,61,54,47,55,62,63
};

#define LC_MAX_COMPS  3   // we only support up to 3 components (Y, Cb, Cr)
#define LC_MAX_BLOCKS_PER_MCU 6  // 4:2:0 = 4Y + 1Cb + 1Cr

// ---- Per-table Huffman state -------------------------------------------

typedef struct {
    // Decoder side
    int      mincode[17];      // mincode[len] = first code of length `len`
    int      maxcode[17];      // maxcode[len] = last code of length `len` (-1 if none)
    int      valptr[17];       // valptr[len] = index into huffval of first symbol of length `len`
    uint8_t  huffval[256];
    int      n_syms;
    // Encoder side
    uint16_t enc_code[256];    // 0 = unused symbol (also check enc_size)
    uint8_t  enc_size[256];    // 0 = symbol not in this table
    uint8_t  present;          // 1 if this table was loaded
} LCHuff;

typedef struct {
    uint8_t id;
    uint8_t hSamp;
    uint8_t vSamp;
    uint8_t qtNo;
    uint8_t dcTblSel;
    uint8_t acTblSel;
} LCComp;

typedef struct {
    // Source
    const uint8_t *src;
    size_t   srcLen;
    size_t   srcPos;          // current byte position in source

    // Output
    uint8_t *out;
    size_t   outCap;
    size_t   outPos;

    // Header info
    int width, height;
    int numComps;
    LCComp comp[LC_MAX_COMPS];
    int hSampMax, vSampMax;
    int mcuPxW, mcuPxH;       // MCU size in source pixels

    // Quant + Huff: present[] tracks which tables are loaded
    LCHuff dcHuff[4];
    LCHuff acHuff[4];
    int restartInterval;      // source DRI value (0 = none)

    // Bit reader (for source scan data; refilled byte-at-a-time with FF00 unstuffing)
    uint32_t inBitBuf;
    int      inBitsLeft;
    int      inHitMarker;     // 1 if we hit a marker (not stuffed 0)
    int      inMarkerByte;    // the marker byte (0xD0..0xD7, 0xD9, etc.)
    size_t   inBytePos;       // next byte in source to read for scan data
    size_t   inBytesEnd;

    // Bit writer (for output scan data)
    uint32_t outBitBuf;       // bits accumulated, LSB-aligned
    int      outBitsLeft;     // valid bits in outBitBuf

    int err;
} LCState;

// ---- Read/write primitives ---------------------------------------------

static int lc_putByte(LCState *s, uint8_t b)
{
    if (s->outPos >= s->outCap) { s->err = LC_ERR_OUT_OVERFLOW; return 0; }
    s->out[s->outPos++] = b;
    return 1;
}

static int lc_putBytes(LCState *s, const uint8_t *p, size_t n)
{
    if (s->outPos + n > s->outCap) { s->err = LC_ERR_OUT_OVERFLOW; return 0; }
    memcpy(s->out + s->outPos, p, n);
    s->outPos += n;
    return 1;
}

// Bit writer for scan data: accumulate MSB-first, byte-stuff 0xFF as 0xFF 0x00.
// outBitBuf holds outBitsLeft bits in its LOW bits (LSB-aligned). When we
// reach >= 8 bits, we shift out the MSB-side and emit the next byte.
static int lc_putBits(LCState *s, uint32_t val, int nbits)
{
    if (nbits <= 0) return 1;
    // Mask val to nbits (defend against caller passing more than nbits worth)
    if (nbits < 32) val &= (1u << nbits) - 1u;

    uint32_t buf = s->outBitBuf;
    int      bits = s->outBitsLeft + nbits;
    buf = (buf << nbits) | val;

    // Flush whole bytes from the MSB side
    while (bits >= 8) {
        bits -= 8;
        uint8_t b = (uint8_t)((buf >> bits) & 0xFFu);
        if (!lc_putByte(s, b)) return 0;
        if (b == 0xFF) {
            if (!lc_putByte(s, 0x00)) return 0;
        }
    }
    if (bits > 0)
        buf &= (1u << bits) - 1u;
    else
        buf = 0;
    s->outBitBuf = buf;
    s->outBitsLeft = bits;
    return 1;
}

// Pad to byte boundary with 1 bits (per JPEG spec).
static int lc_flushBitsToByte(LCState *s)
{
    if (s->outBitsLeft == 0) return 1;
    int pad = 8 - s->outBitsLeft;
    return lc_putBits(s, (1u << pad) - 1u, pad);
}

// ---- Input bit reader (scan data) --------------------------------------

// Refill: try to ensure at least 24 bits in inBitBuf. Stops if a marker is
// encountered. Stuffed 0xFF 0x00 emits 0xFF as data.
static void lc_refillIn(LCState *s)
{
    while (s->inBitsLeft <= 24 && !s->inHitMarker) {
        if (s->inBytePos >= s->inBytesEnd) {
            s->inHitMarker = 1;
            s->inMarkerByte = 0xD9; // synthesize EOI
            return;
        }
        uint8_t b = s->src[s->inBytePos++];
        if (b == 0xFF) {
            if (s->inBytePos >= s->inBytesEnd) {
                s->inHitMarker = 1;
                s->inMarkerByte = 0xD9;
                return;
            }
            uint8_t b2 = s->src[s->inBytePos++];
            if (b2 == 0x00) {
                // Stuffed zero — the data byte is 0xFF
                // Fall through to push b
            } else {
                s->inHitMarker = 1;
                s->inMarkerByte = b2;
                return;
            }
        }
        s->inBitBuf = (s->inBitBuf << 8) | b;
        s->inBitsLeft += 8;
    }
}

// Consume nbits from input. Returns the bits as an unsigned integer.
// Caller must have ensured availability via prior refill.
static uint32_t lc_getBits(LCState *s, int nbits)
{
    if (nbits <= 0) return 0;
    if (s->inBitsLeft < nbits) lc_refillIn(s);
    if (s->inBitsLeft < nbits) {
        // Pad with zero (already at end-of-stream, will trigger error elsewhere)
        int have = s->inBitsLeft;
        uint32_t v = (s->inBitBuf << (nbits - have));
        s->inBitsLeft = 0;
        s->inBitBuf = 0;
        return v & ((nbits == 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u));
    }
    s->inBitsLeft -= nbits;
    uint32_t v = (s->inBitBuf >> s->inBitsLeft) & ((nbits == 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u));
    if (s->inBitsLeft > 0)
        s->inBitBuf &= (1u << s->inBitsLeft) - 1u;
    else
        s->inBitBuf = 0;
    return v;
}

// Decode one Huffman symbol from input. Returns -1 on decode error.
static int lc_decodeHuffSym(LCState *s, const LCHuff *h)
{
    int code = 0;
    for (int len = 1; len <= 16; len++) {
        if (s->inBitsLeft < 1) lc_refillIn(s);
        if (s->inBitsLeft < 1) { s->err = LC_ERR_HUFF_DECODE; return -1; }
        s->inBitsLeft -= 1;
        int bit = (int)((s->inBitBuf >> s->inBitsLeft) & 1u);
        if (s->inBitsLeft > 0)
            s->inBitBuf &= (1u << s->inBitsLeft) - 1u;
        else
            s->inBitBuf = 0;
        code = (code << 1) | bit;
        if (h->maxcode[len] >= 0 && code <= h->maxcode[len]) {
            int idx = h->valptr[len] + (code - h->mincode[len]);
            if (idx < 0 || idx >= h->n_syms) { s->err = LC_ERR_HUFF_DECODE; return -1; }
            return (int)h->huffval[idx];
        }
    }
    s->err = LC_ERR_HUFF_DECODE;
    return -1;
}

// Sign-extend an SSSS-bit value per JPEG convention.
static inline int lc_extendSign(int v, int ssss)
{
    if (ssss <= 0) return 0;
    if (v < (1 << (ssss - 1)))
        v -= (1 << ssss) - 1;
    return v;
}

// Compute SSSS = number of bits needed to represent |v| (0..15).
static inline int lc_bitsForValue(int v)
{
    if (v < 0) v = -v;
    int n = 0;
    while (v) { n++; v >>= 1; }
    return n;
}

// ---- Huffman table builder ---------------------------------------------

// Build encoder + decoder tables from a JPEG DHT BITS array (16 bytes) +
// HUFFVAL array (sum-of-BITS bytes). Per JPEG spec C.2 / Annex C.
static int lc_buildHuffTable(LCHuff *h, const uint8_t *bits16, const uint8_t *huffval, int n_syms)
{
    if (n_syms <= 0 || n_syms > 256) return 0;
    memset(h, 0, sizeof(*h));
    h->n_syms = n_syms;
    memcpy(h->huffval, huffval, (size_t)n_syms);

    // Build mincode/maxcode/valptr (decoder side) and enc_code/enc_size
    int code = 0;
    int p = 0;
    for (int len = 1; len <= 16; len++) {
        int n = bits16[len - 1];
        if (n == 0) {
            h->mincode[len] = 0;
            h->maxcode[len] = -1;
            h->valptr[len] = p;
        } else {
            h->valptr[len] = p;
            h->mincode[len] = code;
            for (int i = 0; i < n; i++) {
                uint8_t sym = huffval[p];
                h->enc_code[sym] = (uint16_t)code;
                h->enc_size[sym] = (uint8_t)len;
                code++;
                p++;
            }
            h->maxcode[len] = code - 1;
        }
        code <<= 1;
    }
    h->present = 1;
    return 1;
}

// ---- Decode/encode one 8x8 block ---------------------------------------

// Decode one 8x8 block of coefficients from input scan data into block[64].
// block[0] = ABSOLUTE DC value (we resolve the differential here so encoder
// can re-differentiate against output's running DC predictor).
// block[1..63] = AC coefficients in JPEG ZIGZAG order (NOT natural order).
//
// `*srcDc` is the source's running DC predictor (input/output).
static int lc_decodeBlock(LCState *s, int *srcDc,
                          const LCHuff *dcH, const LCHuff *acH,
                          int16_t *block)
{
    memset(block, 0, 64 * sizeof(int16_t));

    // DC coefficient
    int t = lc_decodeHuffSym(s, dcH);
    if (t < 0) return 0;
    if (t > 16) { s->err = LC_ERR_HUFF_DECODE; return 0; }
    int diff = 0;
    if (t > 0) {
        if (s->inBitsLeft < t) lc_refillIn(s);
        uint32_t v = lc_getBits(s, t);
        diff = lc_extendSign((int)v, t);
    }
    *srcDc += diff;
    block[0] = (int16_t)*srcDc;

    // AC coefficients (zigzag order, k from 1 to 63)
    int k = 1;
    while (k < 64) {
        int rs = lc_decodeHuffSym(s, acH);
        if (rs < 0) return 0;
        int rrrr = (rs >> 4) & 0xF;
        int ssss = rs & 0xF;
        if (ssss == 0) {
            if (rrrr == 0xF) {
                k += 16;     // ZRL: 16 zeros, no value
                continue;
            }
            break;            // EOB
        }
        k += rrrr;
        if (k >= 64) { s->err = LC_ERR_HUFF_DECODE; return 0; }
        if (s->inBitsLeft < ssss) lc_refillIn(s);
        uint32_t v = lc_getBits(s, ssss);
        block[k] = (int16_t)lc_extendSign((int)v, ssss);
        k++;
    }
    return 1;
}

// Skip-decode a block: decode (advancing input bit position and DC predictor)
// but don't store coefficients. Used for MCUs outside the crop region.
static int lc_skipDecodeBlock(LCState *s, int *srcDc,
                              const LCHuff *dcH, const LCHuff *acH)
{
    int16_t throwaway[64];
    return lc_decodeBlock(s, srcDc, dcH, acH, throwaway);
}

// Encode one 8x8 block to output scan data. block[0] is absolute DC; we
// differentiate against `*outDc` and update it.
static int lc_encodeBlock(LCState *s, int *outDc,
                          const LCHuff *dcH, const LCHuff *acH,
                          const int16_t *block)
{
    // DC: compute delta, then SSSS
    int absDc = block[0];
    int diff = absDc - *outDc;
    *outDc = absDc;
    int ssss = lc_bitsForValue(diff);
    if (ssss > 11) { s->err = LC_ERR_HUFF_ENCODE_MISSING; return 0; }
    if (dcH->enc_size[ssss] == 0) { s->err = LC_ERR_HUFF_ENCODE_MISSING; return 0; }
    if (!lc_putBits(s, dcH->enc_code[ssss], dcH->enc_size[ssss])) return 0;
    if (ssss > 0) {
        // For negative values: store one's-complement form (per JPEG)
        int v = (diff < 0) ? (diff + (1 << ssss) - 1) : diff;
        if (!lc_putBits(s, (uint32_t)v, ssss)) return 0;
    }

    // AC: scan zigzag order, count zero runs, emit (RRRR/SSSS) symbols
    int zeroRun = 0;
    int lastNonZero = 0;
    // Find last non-zero AC coefficient (so we know whether to emit EOB)
    for (int k = 63; k >= 1; k--) {
        if (block[k] != 0) { lastNonZero = k; break; }
    }
    for (int k = 1; k <= lastNonZero; k++) {
        int v = block[k];
        if (v == 0) {
            zeroRun++;
            continue;
        }
        // Emit ZRLs for runs of 16
        while (zeroRun >= 16) {
            if (acH->enc_size[0xF0] == 0) { s->err = LC_ERR_HUFF_ENCODE_MISSING; return 0; }
            if (!lc_putBits(s, acH->enc_code[0xF0], acH->enc_size[0xF0])) return 0;
            zeroRun -= 16;
        }
        int s2 = lc_bitsForValue(v);
        if (s2 > 10) { s->err = LC_ERR_HUFF_ENCODE_MISSING; return 0; }
        int rs = (zeroRun << 4) | s2;
        if (acH->enc_size[rs] == 0) { s->err = LC_ERR_HUFF_ENCODE_MISSING; return 0; }
        if (!lc_putBits(s, acH->enc_code[rs], acH->enc_size[rs])) return 0;
        int vv = (v < 0) ? (v + (1 << s2) - 1) : v;
        if (!lc_putBits(s, (uint32_t)vv, s2)) return 0;
        zeroRun = 0;
    }
    // If we didn't reach k=63 with non-zero, emit EOB
    if (lastNonZero < 63) {
        if (acH->enc_size[0x00] == 0) { s->err = LC_ERR_HUFF_ENCODE_MISSING; return 0; }
        if (!lc_putBits(s, acH->enc_code[0x00], acH->enc_size[0x00])) return 0;
    }
    return 1;
}

// ---- Source restart-marker handling ------------------------------------

// Advance past a source restart marker (FFD0..FFD7). Called when we expect
// one (after every restartInterval MCUs in the source). Resets srcDcPred[].
// Source bit reader gets byte-aligned and the marker bytes are consumed.
static int lc_consumeSrcRestart(LCState *s, int *srcDc)
{
    // Discard remaining bits in the input bit buffer. Restart markers always
    // appear on a byte boundary, and any leftover bits between MCU end and
    // marker are pad bits (1s) from the encoder, so safe to drop.
    s->inBitsLeft = 0;
    s->inBitBuf = 0;

    // The restart marker may already be sitting in inHitMarker (if a refill
    // grabbed it), OR it may be in the next 2 bytes of the source.
    if (s->inHitMarker) {
        if (s->inMarkerByte < 0xD0 || s->inMarkerByte > 0xD7) {
            s->err = LC_ERR_BAD_MARKER;
            return 0;
        }
        s->inHitMarker = 0;
        s->inMarkerByte = 0;
    } else {
        if (s->inBytePos + 2 > s->inBytesEnd) { s->err = LC_ERR_TRUNCATED; return 0; }
        if (s->src[s->inBytePos] != 0xFF) { s->err = LC_ERR_BAD_MARKER; return 0; }
        uint8_t mb = s->src[s->inBytePos + 1];
        if (mb < 0xD0 || mb > 0xD7) { s->err = LC_ERR_BAD_MARKER; return 0; }
        s->inBytePos += 2;
    }
    srcDc[0] = srcDc[1] = srcDc[2] = 0;
    return 1;
}

// ---- Marker walker / header parser -------------------------------------

// Read big-endian u16 from `s->src` at offset `pos`.
static inline uint16_t lc_be16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }

// Walk source markers from `s->srcPos`. For each marker:
//   - Emit DQT / DHT / APP* / COM verbatim to output (and parse DHT for our tables).
//   - Modify SOF dimensions (cropW × cropH) and emit.
//   - When we hit SOS, parse it and emit; then the caller proceeds to scan-data.
// Returns 1 on success; sets s->err and returns 0 on failure.
//
// On exit (success), s->srcPos points at the first byte of compressed scan
// data (right after SOS marker bytes).
static int lc_parseHeader(LCState *s, int cropW, int cropH)
{
    // Verify SOI
    if (s->srcLen < 4 || s->src[0] != 0xFF || s->src[1] != 0xD8) {
        s->err = LC_ERR_NOT_JPEG;
        return 0;
    }
    if (!lc_putByte(s, 0xFF) || !lc_putByte(s, 0xD8)) return 0;
    s->srcPos = 2;

    while (s->srcPos + 4 <= s->srcLen) {
        if (s->src[s->srcPos] != 0xFF) { s->err = LC_ERR_BAD_MARKER; return 0; }
        // Skip fill bytes (run of 0xFF)
        while (s->srcPos < s->srcLen && s->src[s->srcPos] == 0xFF) s->srcPos++;
        if (s->srcPos >= s->srcLen) { s->err = LC_ERR_TRUNCATED; return 0; }
        uint8_t marker = s->src[s->srcPos++];

        // Markers without segment payload
        if (marker == 0x00) continue; // shouldn't happen here, but guard
        if (marker >= 0xD0 && marker <= 0xD7) continue; // RSTm — shouldn't appear in header
        if (marker == 0xD9) { s->err = LC_ERR_BAD_MARKER; return 0; } // EOI before SOS
        if (marker == 0xD8) continue; // duplicate SOI

        // Standard segments have a 2-byte length
        if (s->srcPos + 2 > s->srcLen) { s->err = LC_ERR_TRUNCATED; return 0; }
        uint16_t segLen = lc_be16(&s->src[s->srcPos]);
        if (segLen < 2 || s->srcPos + segLen > s->srcLen) { s->err = LC_ERR_TRUNCATED; return 0; }
        const uint8_t *seg = &s->src[s->srcPos];        // points at length bytes
        const uint8_t *segData = seg + 2;               // points at payload (after length)
        size_t segPayload = (size_t)(segLen - 2);

        switch (marker) {
            case 0xC0: { // SOF0 (baseline)
                if (segPayload < 6) { s->err = LC_ERR_BAD_SOF; return 0; }
                uint8_t precision = segData[0];
                if (precision != 8) { s->err = LC_ERR_NOT_BASELINE; return 0; }
                int H = (segData[1] << 8) | segData[2];
                int W = (segData[3] << 8) | segData[4];
                int Nf = segData[5];
                if (Nf < 1 || Nf > LC_MAX_COMPS) { s->err = LC_ERR_BAD_NUM_COMPS; return 0; }
                if ((size_t)(6 + Nf * 3) != segPayload) { s->err = LC_ERR_BAD_SOF; return 0; }
                s->width = W;
                s->height = H;
                s->numComps = Nf;
                s->hSampMax = 0; s->vSampMax = 0;
                for (int i = 0; i < Nf; i++) {
                    s->comp[i].id    = segData[6 + i*3 + 0];
                    uint8_t hv      = segData[6 + i*3 + 1];
                    s->comp[i].hSamp = (hv >> 4) & 0xF;
                    s->comp[i].vSamp = hv & 0xF;
                    s->comp[i].qtNo  = segData[6 + i*3 + 2];
                    if (s->comp[i].hSamp > s->hSampMax) s->hSampMax = s->comp[i].hSamp;
                    if (s->comp[i].vSamp > s->vSampMax) s->vSampMax = s->comp[i].vSamp;
                }
                s->mcuPxW = s->hSampMax * 8;
                s->mcuPxH = s->vSampMax * 8;

                // Validate crop alignment & bounds against ORIGINAL image
                if (cropW <= 0 || cropH <= 0) { s->err = LC_ERR_BAD_ARG; return 0; }
                // We stash the requested cropW/H here and validate after we
                // know cropX/cropY (passed via state's outBitsLeft hack? No
                // we'll thread them through differently). The actual checks
                // happen in the public entrypoint before we even start
                // parsing, since alignment depends on subsampling.

                // Emit modified SOF: same length, but H and W replaced by cropH and cropW
                if (!lc_putByte(s, 0xFF)) return 0;
                if (!lc_putByte(s, 0xC0)) return 0;
                if (!lc_putByte(s, (uint8_t)(segLen >> 8))) return 0;
                if (!lc_putByte(s, (uint8_t)(segLen & 0xFF))) return 0;
                if (!lc_putByte(s, precision)) return 0;
                if (!lc_putByte(s, (uint8_t)((cropH >> 8) & 0xFF))) return 0;
                if (!lc_putByte(s, (uint8_t)(cropH & 0xFF))) return 0;
                if (!lc_putByte(s, (uint8_t)((cropW >> 8) & 0xFF))) return 0;
                if (!lc_putByte(s, (uint8_t)(cropW & 0xFF))) return 0;
                if (!lc_putByte(s, (uint8_t)Nf)) return 0;
                if (!lc_putBytes(s, &segData[6], (size_t)Nf * 3)) return 0;
                break;
            }
            case 0xC1: case 0xC2: case 0xC3:
            case 0xC5: case 0xC6: case 0xC7:
            case 0xC9: case 0xCA: case 0xCB:
            case 0xCD: case 0xCE: case 0xCF:
                s->err = LC_ERR_NOT_BASELINE;
                return 0;

            case 0xC4: { // DHT
                // Parse DHT for our use, AND emit verbatim to output.
                size_t pos = 0;
                while (pos < segPayload) {
                    if (pos + 17 > segPayload) { s->err = LC_ERR_BAD_DHT; return 0; }
                    uint8_t tcth = segData[pos++];
                    int Tc = (tcth >> 4) & 0xF;  // 0=DC, 1=AC
                    int Th = tcth & 0xF;          // table index 0..3
                    if (Tc > 1 || Th > 3) { s->err = LC_ERR_BAD_DHT; return 0; }
                    const uint8_t *bits = &segData[pos];
                    pos += 16;
                    int nSyms = 0;
                    for (int i = 0; i < 16; i++) nSyms += bits[i];
                    if (nSyms < 0 || nSyms > 256) { s->err = LC_ERR_BAD_DHT; return 0; }
                    if (pos + (size_t)nSyms > segPayload) { s->err = LC_ERR_BAD_DHT; return 0; }
                    const uint8_t *vals = &segData[pos];
                    pos += (size_t)nSyms;
                    LCHuff *h = (Tc == 0) ? &s->dcHuff[Th] : &s->acHuff[Th];
                    if (!lc_buildHuffTable(h, bits, vals, nSyms)) { s->err = LC_ERR_BAD_DHT; return 0; }
                }
                if (!lc_putByte(s, 0xFF) || !lc_putByte(s, 0xC4)) return 0;
                if (!lc_putBytes(s, seg, segLen)) return 0;
                break;
            }
            case 0xDB: { // DQT — just emit verbatim
                if (!lc_putByte(s, 0xFF) || !lc_putByte(s, 0xDB)) return 0;
                if (!lc_putBytes(s, seg, segLen)) return 0;
                break;
            }
            case 0xDD: { // DRI — record interval, but DON'T emit (we use no output DRI)
                if (segPayload < 2) { s->err = LC_ERR_BAD_MARKER; return 0; }
                s->restartInterval = (segData[0] << 8) | segData[1];
                break;
            }
            case 0xDA: { // SOS
                if (segPayload < 1) { s->err = LC_ERR_BAD_SOS; return 0; }
                int Ns = segData[0];
                if (Ns < 1 || Ns > LC_MAX_COMPS) { s->err = LC_ERR_BAD_SOS; return 0; }
                if ((size_t)(1 + Ns * 2 + 3) != segPayload) { s->err = LC_ERR_BAD_SOS; return 0; }
                for (int i = 0; i < Ns; i++) {
                    uint8_t cs = segData[1 + i*2 + 0];
                    uint8_t tt = segData[1 + i*2 + 1];
                    int dcSel = (tt >> 4) & 0xF;
                    int acSel = tt & 0xF;
                    // Find component by id
                    int ci;
                    for (ci = 0; ci < s->numComps; ci++) {
                        if (s->comp[ci].id == cs) break;
                    }
                    if (ci >= s->numComps) { s->err = LC_ERR_BAD_SOS; return 0; }
                    s->comp[ci].dcTblSel = (uint8_t)dcSel;
                    s->comp[ci].acTblSel = (uint8_t)acSel;
                }
                // Emit SOS verbatim (it doesn't reference image dimensions)
                if (!lc_putByte(s, 0xFF) || !lc_putByte(s, 0xDA)) return 0;
                if (!lc_putBytes(s, seg, segLen)) return 0;
                // Advance source past SOS to start of compressed data
                s->srcPos += segLen;
                s->inBytePos = s->srcPos;
                s->inBytesEnd = s->srcLen;
                return 1;
            }
            default: {
                // APPn (E0..EF), COM (FE), and any other length-segment marker:
                // emit verbatim.
                if (!lc_putByte(s, 0xFF) || !lc_putByte(s, marker)) return 0;
                if (!lc_putBytes(s, seg, segLen)) return 0;
                break;
            }
        }
        s->srcPos += segLen;
    }
    s->err = LC_ERR_TRUNCATED;
    return 0;
}

// ---- Public API --------------------------------------------------------

// Lossless MCU-aligned crop. See file header for full contract.
static int JPEG_losslessCrop(const uint8_t *src, size_t srcLen,
                             uint8_t *out, size_t outCap,
                             int cropX, int cropY, int cropW, int cropH,
                             int *outErr)
{
    if (outErr) *outErr = LC_OK;
    if (!src || srcLen < 4 || !out || outCap < 32 ||
        cropX < 0 || cropY < 0 || cropW <= 0 || cropH <= 0) {
        if (outErr) *outErr = LC_ERR_BAD_ARG;
        return 0;
    }

    // LCState is ~10 KB (8 Huffman tables × ~1.2 KB each — encoder + decoder
    // sides for 4 DC + 4 AC slots per JPEG spec). Heap-alloc rather than
    // burn the caller's stack. On ESP32 the loopTask stack is 8 KB so this
    // would otherwise trip the stack-canary watchpoint on entry.
    LCState *stp = (LCState *)malloc(sizeof(LCState));
    if (!stp) { if (outErr) *outErr = LC_ERR_INTERNAL; return 0; }
    LCState &st = *stp;
    memset(&st, 0, sizeof(st));
    st.src = src;
    st.srcLen = srcLen;
    st.out = out;
    st.outCap = outCap;
    st.outPos = 0;
    st.err = LC_OK;
    st.restartInterval = 0;

    // Parse header (emits SOI + APPn + DQT + DHT + modified SOF + SOS to out).
    if (!lc_parseHeader(&st, cropW, cropH)) {
        if (outErr) *outErr = st.err ? st.err : LC_ERR_INTERNAL;
        free(stp); return 0;
    }

    // Sanity checks on what we got from the header
    if (st.numComps < 1 || st.numComps > LC_MAX_COMPS) {
        if (outErr) *outErr = LC_ERR_BAD_NUM_COMPS;
        free(stp); return 0;
    }
    if (st.mcuPxW <= 0 || st.mcuPxH <= 0) {
        if (outErr) *outErr = LC_ERR_BAD_SOF;
        free(stp); return 0;
    }
    // MCU alignment of crop in source pixels
    if ((cropX % st.mcuPxW) != 0 || (cropW % st.mcuPxW) != 0 ||
        (cropY % st.mcuPxH) != 0 || (cropH % st.mcuPxH) != 0) {
        if (outErr) *outErr = LC_ERR_NOT_MCU_ALIGNED;
        free(stp); return 0;
    }
    // Crop bounds (allow last MCU row/col to extend past height/width per JPEG spec)
    if (cropX + cropW > ((st.width + st.mcuPxW - 1) / st.mcuPxW) * st.mcuPxW ||
        cropY + cropH > ((st.height + st.mcuPxH - 1) / st.mcuPxH) * st.mcuPxH) {
        if (outErr) *outErr = LC_ERR_CROP_OOB;
        free(stp); return 0;
    }

    // Compute MCU grid (in source pixel units)
    int srcMcuCols = (st.width + st.mcuPxW - 1) / st.mcuPxW;
    int srcMcuRows = (st.height + st.mcuPxH - 1) / st.mcuPxH;
    int cropMcuX0 = cropX / st.mcuPxW;
    int cropMcuY0 = cropY / st.mcuPxH;
    int cropMcuX1 = (cropX + cropW) / st.mcuPxW;
    int cropMcuY1 = (cropY + cropH) / st.mcuPxH;

    // DC predictors
    int srcDc[LC_MAX_COMPS] = {0, 0, 0};
    int outDc[LC_MAX_COMPS] = {0, 0, 0};
    int srcMcuCounter = 0;

    int16_t blockBuf[64];

    for (int my = 0; my < srcMcuRows; my++) {
        int yIn = (my >= cropMcuY0 && my < cropMcuY1);
        for (int mx = 0; mx < srcMcuCols; mx++) {
            int xIn = (mx >= cropMcuX0 && mx < cropMcuX1);
            int keep = yIn && xIn;

            // Decode each block of this MCU (interleaved: comp0 blocks, comp1 blocks, comp2 blocks)
            for (int ci = 0; ci < st.numComps; ci++) {
                int blocksThisComp = (int)st.comp[ci].hSamp * (int)st.comp[ci].vSamp;
                const LCHuff *dcH = &st.dcHuff[st.comp[ci].dcTblSel];
                const LCHuff *acH = &st.acHuff[st.comp[ci].acTblSel];
                if (!dcH->present || !acH->present) {
                    if (outErr) *outErr = LC_ERR_BAD_DHT;
                    free(stp); return 0;
                }
                for (int bi = 0; bi < blocksThisComp; bi++) {
                    if (keep) {
                        if (!lc_decodeBlock(&st, &srcDc[ci], dcH, acH, blockBuf)) {
                            if (outErr) *outErr = st.err ? st.err : LC_ERR_INTERNAL;
                            free(stp); return 0;
                        }
                        if (!lc_encodeBlock(&st, &outDc[ci], dcH, acH, blockBuf)) {
                            if (outErr) *outErr = st.err ? st.err : LC_ERR_INTERNAL;
                            free(stp); return 0;
                        }
                    } else {
                        if (!lc_skipDecodeBlock(&st, &srcDc[ci], dcH, acH)) {
                            if (outErr) *outErr = st.err ? st.err : LC_ERR_INTERNAL;
                            free(stp); return 0;
                        }
                    }
                }
            }

            // Source restart interval handling
            srcMcuCounter++;
            int isLastMcu = (my == srcMcuRows - 1) && (mx == srcMcuCols - 1);
            if (st.restartInterval > 0 && srcMcuCounter >= st.restartInterval && !isLastMcu) {
                srcMcuCounter = 0;
                // After every restartInterval source MCUs, source has FFD0..FFD7
                // and DC predictors reset. We consume the marker and reset.
                if (!lc_consumeSrcRestart(&st, srcDc)) {
                    if (outErr) *outErr = st.err ? st.err : LC_ERR_INTERNAL;
                    free(stp); return 0;
                }
            }
        }
    }

    // Pad output bit buffer to byte boundary, then write EOI
    if (!lc_flushBitsToByte(&st)) {
        if (outErr) *outErr = st.err ? st.err : LC_ERR_INTERNAL;
        free(stp); return 0;
    }
    if (!lc_putByte(&st, 0xFF) || !lc_putByte(&st, 0xD9)) {
        if (outErr) *outErr = st.err ? st.err : LC_ERR_INTERNAL;
        free(stp); return 0;
    }

    int ret = (int)st.outPos;
    free(stp);
    return ret;
}

#endif // JPEG_LOSSLESS_CROP_INL
