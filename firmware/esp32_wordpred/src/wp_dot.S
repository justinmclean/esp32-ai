/* ESP32-S3 PIE int8 x int8 row dot products for the word predictor, in the style of
 * runtime/llm_s3_dot.S.
 *
 *   void wp_dot96_s8 (const int8_t *w, const int8_t *x, int32_t *out, uint32_t rows);
 *   void wp_dot256_s8(const int8_t *w, const int8_t *x, int32_t *out, uint32_t rows);
 *
 * out[r] = sum_j w[r][j] * x[j], exactly: rows of 96 or 256 int8, one after another.
 * |sum| <= 256 * 127 * 127, well inside the low 32 bits of the 40-bit ACCX.
 * w and x must be 16-byte aligned: ee.vld.128 ignores the low four address bits.
 * q0..q7 and ACCX are scratch. */

/* 96 columns: x stays in q0..q5 for every row; q6 and q7 take turns with the row. */
.section .iram1,"ax"
.align 4
.global wp_dot96_s8
.type wp_dot96_s8,@function
wp_dot96_s8:
    entry a1,16
    ee.vld.128.ip q0,a3,16
    ee.vld.128.ip q1,a3,16
    ee.vld.128.ip q2,a3,16
    ee.vld.128.ip q3,a3,16
    ee.vld.128.ip q4,a3,16
    ee.vld.128.ip q5,a3,16
    loopnez a5,.Ldot96_end
    ee.zero.accx
    ee.vld.128.ip q6,a2,16
    ee.vld.128.ip q7,a2,16
    ee.vmulas.s8.accx q0,q6
    ee.vld.128.ip q6,a2,16
    ee.vmulas.s8.accx q1,q7
    ee.vld.128.ip q7,a2,16
    ee.vmulas.s8.accx q2,q6
    ee.vld.128.ip q6,a2,16
    ee.vmulas.s8.accx q3,q7
    ee.vld.128.ip q7,a2,16
    ee.vmulas.s8.accx q4,q6
    ee.vmulas.s8.accx q5,q7
    rur.accx_0 a8
    s32i a8,a4,0
    addi a4,a4,4
.Ldot96_end:
    retw.n
.size wp_dot96_s8,.-wp_dot96_s8

/* 256 columns: too many for the registers, so x is read again for each row (it stays in
 * the cache). */
.section .iram1,"ax"
.align 4
.global wp_dot256_s8
.type wp_dot256_s8,@function
wp_dot256_s8:
    entry a1,16
    loopnez a5,.Ldot256_end
    mov a7,a3
    ee.zero.accx
    .rept 8
    ee.vld.128.ip q0,a2,16
    ee.vld.128.ip q1,a7,16
    ee.vld.128.ip q2,a2,16
    ee.vld.128.ip q3,a7,16
    ee.vmulas.s8.accx q0,q1
    ee.vmulas.s8.accx q2,q3
    .endr
    rur.accx_0 a8
    s32i a8,a4,0
    addi a4,a4,4
.Ldot256_end:
    retw.n
.size wp_dot256_s8,.-wp_dot256_s8
