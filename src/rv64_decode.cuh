#pragma once

#include <stdint.h>

namespace gpuvm {

// ============================================================================
// RV64GC Instruction Decoder & RVC (16-bit Compressed -> 32-bit) Expander
// Shared __host__ __device__ implementation used by Arch A/B/C AND Arch D JIT!
// ============================================================================

#ifdef __CUDACC__
#define GPUVM_HD __host__ __device__ __forceinline__
#else
#define GPUVM_HD inline
#endif

// Standard 32-bit immediate extractors
GPUVM_HD int64_t rv_imm_i(uint32_t insn) {
    return (int64_t)((int32_t)insn >> 20);
}
GPUVM_HD int64_t rv_imm_s(uint32_t insn) {
    int32_t v = ((int32_t)(insn & 0xFE000000u) >> 20) | (int32_t)((insn >> 7) & 0x1Fu);
    return (int64_t)v;
}
GPUVM_HD int64_t rv_imm_b(uint32_t insn) {
    uint32_t u = (((insn >> 31) & 1u) << 12)
               | (((insn >> 7)  & 1u) << 11)
               | (((insn >> 25) & 0x3Fu) << 5)
               | (((insn >> 8)  & 0xFu) << 1);
    return (int64_t)((int32_t)(u << 19) >> 19);
}
GPUVM_HD int64_t rv_imm_u(uint32_t insn) {
    return (int64_t)(int32_t)(insn & 0xFFFFF000u);
}
GPUVM_HD int64_t rv_imm_j(uint32_t insn) {
    uint32_t u = (((insn >> 31) & 1u) << 20)
               | (((insn >> 12) & 0xFFu) << 12)
               | (((insn >> 20) & 1u) << 11)
               | (((insn >> 21) & 0x3FFu) << 1);
    return (int64_t)((int32_t)(u << 11) >> 11);
}

// Helper encoders for RVC -> 32-bit canonical RV64GC expansion
GPUVM_HD uint32_t enc_i(uint32_t op, uint32_t rd, uint32_t f3, uint32_t rs1, int32_t imm) {
    return (((uint32_t)imm & 0xFFFu) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
GPUVM_HD uint32_t enc_r(uint32_t op, uint32_t rd, uint32_t f3, uint32_t rs1, uint32_t rs2, uint32_t f7) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
GPUVM_HD uint32_t enc_s(uint32_t op, uint32_t f3, uint32_t rs1, uint32_t rs2, int32_t imm) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 5) & 0x7Fu) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 0x1Fu) << 7) | op;
}
GPUVM_HD uint32_t enc_b(uint32_t f3, uint32_t rs1, uint32_t rs2, int32_t imm) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) | (rs2 << 20) | (rs1 << 15)
         | (f3 << 12) | (((u >> 1) & 0xFu) << 8) | (((u >> 11) & 1u) << 7) | 0x63u;
}
GPUVM_HD uint32_t enc_u(uint32_t op, uint32_t rd, int32_t imm_shifted) {
    return ((uint32_t)imm_shifted & 0xFFFFF000u) | (rd << 7) | op;
}
GPUVM_HD uint32_t enc_j(uint32_t rd, int32_t imm) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 20) & 1u) << 31) | (((u >> 1) & 0x3FFu) << 21) | (((u >> 11) & 1u) << 20)
         | (((u >> 12) & 0xFFu) << 12) | (rd << 7) | 0x6Fu;
}

// Expand 16-bit RV64DC compressed instruction into standard 32-bit RV64GC instruction.
// Returns 0 (illegal instruction) if invalid/reserved encoding.
GPUVM_HD uint32_t rv64_expand_rvc(uint16_t c) {
    uint32_t q  = c & 3u;
    uint32_t f3 = (c >> 13) & 7u;

    if (q == 0) {
        uint32_t rdp  = 8u + ((c >> 2) & 7u);
        uint32_t rs1p = 8u + ((c >> 7) & 7u);
        switch (f3) {
            case 0: { // C.ADDI4SPN
                uint32_t nzuimm = (((c >> 6) & 1u) << 2)
                                | (((c >> 5) & 1u) << 3)
                                | (((c >> 11) & 3u) << 4)
                                | (((c >> 7) & 0xFu) << 6);
                if (nzuimm == 0) return 0; // illegal
                return enc_i(0x13u, rdp, 0u, 2u, (int32_t)nzuimm);
            }
            case 1: { // C.FLD
                uint32_t uimm = (((c >> 10) & 7u) << 3) | (((c >> 5) & 3u) << 6);
                return enc_i(0x07u, rdp, 3u, rs1p, (int32_t)uimm);
            }
            case 2: { // C.LW
                uint32_t uimm = (((c >> 6) & 1u) << 2) | (((c >> 10) & 7u) << 3) | (((c >> 5) & 1u) << 6);
                return enc_i(0x03u, rdp, 2u, rs1p, (int32_t)uimm);
            }
            case 3: { // C.LD (RV64)
                uint32_t uimm = (((c >> 10) & 7u) << 3) | (((c >> 5) & 3u) << 6);
                return enc_i(0x03u, rdp, 3u, rs1p, (int32_t)uimm);
            }
            case 5: { // C.FSD
                uint32_t uimm = (((c >> 10) & 7u) << 3) | (((c >> 5) & 3u) << 6);
                return enc_s(0x27u, 3u, rs1p, rdp, (int32_t)uimm);
            }
            case 6: { // C.SW
                uint32_t uimm = (((c >> 6) & 1u) << 2) | (((c >> 10) & 7u) << 3) | (((c >> 5) & 1u) << 6);
                return enc_s(0x23u, 2u, rs1p, rdp, (int32_t)uimm);
            }
            case 7: { // C.SD (RV64)
                uint32_t uimm = (((c >> 10) & 7u) << 3) | (((c >> 5) & 3u) << 6);
                return enc_s(0x23u, 3u, rs1p, rdp, (int32_t)uimm);
            }
            default: return 0;
        }
    } else if (q == 1) {
        uint32_t rd = (c >> 7) & 0x1Fu;
        int32_t imm6 = (int32_t)((((c >> 12) & 1u) << 5) | ((c >> 2) & 0x1Fu));
        if (imm6 & 0x20) imm6 |= ~0x3F;
        switch (f3) {
            case 0: // C.NOP / C.ADDI
                return enc_i(0x13u, rd, 0u, rd, imm6);
            case 1: // C.ADDIW (RV64)
                if (rd == 0) return 0;
                return enc_i(0x1Bu, rd, 0u, rd, imm6);
            case 2: // C.LI
                return enc_i(0x13u, rd, 0u, 0u, imm6);
            case 3:
                if (rd == 2) { // C.ADDI16SP
                    int32_t nz = (int32_t)(
                        (((c >> 6) & 1u) << 4) | (((c >> 2) & 1u) << 5) |
                        (((c >> 5) & 1u) << 6) | (((c >> 3) & 3u) << 7) |
                        (((c >> 12) & 1u) << 9));
                    if (nz == 0) return 0;
                    if (nz & 0x200) nz |= ~0x3FF;
                    return enc_i(0x13u, 2u, 0u, 2u, nz);
                } else { // C.LUI
                    if (imm6 == 0) return 0;
                    return enc_u(0x37u, rd, imm6 << 12);
                }
            case 4: { // ALU ops
                uint32_t sub  = (c >> 10) & 3u;
                uint32_t rdp  = 8u + ((c >> 7) & 7u);
                uint32_t rs2p = 8u + ((c >> 2) & 7u);
                uint32_t shamt = (((c >> 12) & 1u) << 5) | ((c >> 2) & 0x1Fu);
                if (sub == 0) return enc_i(0x13u, rdp, 5u, rdp, (int32_t)shamt);          // C.SRLI
                if (sub == 1) return enc_i(0x13u, rdp, 5u, rdp, (int32_t)(0x400u | shamt)); // C.SRAI
                if (sub == 2) return enc_i(0x13u, rdp, 7u, rdp, imm6);                     // C.ANDI
                uint32_t b12 = (c >> 12) & 1u;
                uint32_t f2  = (c >> 5) & 3u;
                if (b12 == 0) {
                    if (f2 == 0) return enc_r(0x33u, rdp, 0u, rdp, rs2p, 0x20u); // C.SUB
                    if (f2 == 1) return enc_r(0x33u, rdp, 4u, rdp, rs2p, 0x00u); // C.XOR
                    if (f2 == 2) return enc_r(0x33u, rdp, 6u, rdp, rs2p, 0x00u); // C.OR
                    return              enc_r(0x33u, rdp, 7u, rdp, rs2p, 0x00u); // C.AND
                } else {
                    if (f2 == 0) return enc_r(0x3Bu, rdp, 0u, rdp, rs2p, 0x20u); // C.SUBW
                    if (f2 == 1) return enc_r(0x3Bu, rdp, 0u, rdp, rs2p, 0x00u); // C.ADDW
                    return 0;
                }
            }
            case 5: { // C.J
                uint32_t u = (((c >> 3) & 7u) << 1)
                           | (((c >> 11) & 1u) << 4)
                           | (((c >> 2) & 1u) << 5)
                           | (((c >> 7) & 1u) << 6)
                           | (((c >> 6) & 1u) << 7)
                           | (((c >> 9) & 3u) << 8)
                           | (((c >> 8) & 1u) << 10)
                           | (((c >> 12) & 1u) << 11);
                int32_t off = (int32_t)(u << 20) >> 20;
                return enc_j(0u, off);
            }
            case 6: // C.BEQZ
            case 7: { // C.BNEZ
                uint32_t rs1p = 8u + ((c >> 7) & 7u);
                uint32_t u = (((c >> 3) & 3u) << 1)
                           | (((c >> 10) & 3u) << 3)
                           | (((c >> 2) & 1u) << 5)
                           | (((c >> 5) & 3u) << 6)
                           | (((c >> 12) & 1u) << 8);
                int32_t off = (int32_t)(u << 23) >> 23;
                return enc_b((f3 == 6) ? 0u : 1u, rs1p, 0u, off);
            }
            default: return 0;
        }
    } else if (q == 2) {
        uint32_t rd  = (c >> 7) & 0x1Fu;
        uint32_t rs2 = (c >> 2) & 0x1Fu;
        switch (f3) {
            case 0: { // C.SLLI
                uint32_t shamt = (((c >> 12) & 1u) << 5) | rs2;
                return enc_i(0x13u, rd, 1u, rd, (int32_t)shamt);
            }
            case 1: { // C.FLDSP
                uint32_t uimm = (((c >> 5) & 3u) << 3) | (((c >> 12) & 1u) << 5) | (((c >> 2) & 7u) << 6);
                return enc_i(0x07u, rd, 3u, 2u, (int32_t)uimm);
            }
            case 2: { // C.LWSP
                if (rd == 0) return 0;
                uint32_t uimm = (((c >> 4) & 7u) << 2) | (((c >> 12) & 1u) << 5) | (((c >> 2) & 3u) << 6);
                return enc_i(0x03u, rd, 2u, 2u, (int32_t)uimm);
            }
            case 3: { // C.LDSP (RV64)
                if (rd == 0) return 0;
                uint32_t uimm = (((c >> 5) & 3u) << 3) | (((c >> 12) & 1u) << 5) | (((c >> 2) & 7u) << 6);
                return enc_i(0x03u, rd, 3u, 2u, (int32_t)uimm);
            }
            case 4: {
                uint32_t b12 = (c >> 12) & 1u;
                if (b12 == 0) {
                    if (rs2 == 0) { // C.JR
                        if (rd == 0) return 0;
                        return enc_i(0x67u, 0u, 0u, rd, 0);
                    }
                    return enc_r(0x33u, rd, 0u, 0u, rs2, 0u); // C.MV
                } else {
                    if (rd == 0 && rs2 == 0) return 0x00100073u; // C.EBREAK
                    if (rs2 == 0) return enc_i(0x67u, 1u, 0u, rd, 0); // C.JALR
                    return enc_r(0x33u, rd, 0u, rd, rs2, 0u); // C.ADD
                }
            }
            case 5: { // C.FSDSP
                uint32_t uimm = (((c >> 10) & 7u) << 3) | (((c >> 7) & 7u) << 6);
                return enc_s(0x27u, 3u, 2u, rs2, (int32_t)uimm);
            }
            case 6: { // C.SWSP
                uint32_t uimm = (((c >> 9) & 0xFu) << 2) | (((c >> 7) & 3u) << 6);
                return enc_s(0x23u, 2u, 2u, rs2, (int32_t)uimm);
            }
            case 7: { // C.SDSP (RV64)
                uint32_t uimm = (((c >> 10) & 7u) << 3) | (((c >> 7) & 7u) << 6);
                return enc_s(0x23u, 3u, 2u, rs2, (int32_t)uimm);
            }
            default: return 0;
        }
    }
    return 0;
}

} // namespace gpuvm
