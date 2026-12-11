use super::instruction::VmInstruction;
use super::opcodes::{VmOpcode, decode_opcode};
use super::registers::RegisterFile;

pub(crate) const FSCAL_MASK: u64 = 0x80F0000000000000;

pub fn execute_fpu_bitwise_instruction(
    registers: &mut RegisterFile,
    instruction: VmInstruction,
) -> Result<(), String> {
    let operation = decode_opcode(instruction.opcode);
    let dst = instruction.dst as usize % 8;

    match operation {
        VmOpcode::FswapR => {
            if dst < 4 {
                let register = &mut registers.f[dst];
                std::mem::swap(&mut register.lo, &mut register.hi);
            } else {
                let register = &mut registers.e[dst - 4];
                std::mem::swap(&mut register.lo, &mut register.hi);
            }
        }

        VmOpcode::FscalR => {
            let register = &mut registers.f[dst % 4];

            register.lo = f64::from_bits(register.lo.to_bits() ^ FSCAL_MASK);

            register.hi = f64::from_bits(register.hi.to_bits() ^ FSCAL_MASK);
        }

        VmOpcode::Nop => {}

        _ => {
            return Err(format!(
                "Instruccion FPU bitwise no implementada: {:?}",
                operation
            ));
        }
    }

    Ok(())
}

#[cfg(target_arch = "x86_64")]
pub fn execute_fpu_arithmetic_instruction(
    registers: &mut RegisterFile,
    instruction: VmInstruction,
    rounding_mode: u32,
) -> Result<(), String> {
    if rounding_mode > 3 {
        return Err(format!("Modo de redondeo invalido: {}", rounding_mode));
    }

    let operation = decode_opcode(instruction.opcode);
    let dst = instruction.dst as usize % 4;
    let src = instruction.src as usize % 4;

    let destination = registers.f[dst];
    let source = registers.a[src];

    let a = [destination.lo, destination.hi];
    let b = [source.lo, source.hi];

    let result = match operation {
        VmOpcode::FaddR => super::sse2::add_f64x2(a, b, rounding_mode),

        VmOpcode::FsubR => super::sse2::sub_f64x2(a, b, rounding_mode),

        _ => {
            return Err(format!(
                "Instruccion FPU aritmetica no implementada: {:?}",
                operation
            ));
        }
    };

    registers.f[dst] = super::registers::FpuRegister {
        lo: result[0],
        hi: result[1],
    };

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::registers::FpuRegister;
    use super::*;

    fn instruction(opcode: u8, dst: u8) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src: 0,
            modifier: 0,
            immediate: 0,
        }
    }

    #[test]
    fn fswap_f_register() {
        let mut registers = RegisterFile::new();
        registers.f[0] = FpuRegister::from_bits(0x1111, 0x2222);

        let opcode = (0u16..256)
            .find(|&i| decode_opcode(i as u8) == VmOpcode::FswapR)
            .unwrap() as u8;

        execute_fpu_bitwise_instruction(&mut registers, instruction(opcode, 0)).unwrap();

        assert_eq!(registers.f[0].bits(), [0x2222, 0x1111]);
    }

    #[test]
    fn fswap_e_register() {
        let mut registers = RegisterFile::new();
        registers.e[0] = FpuRegister::from_bits(0x3333, 0x4444);

        let opcode = (0u16..256)
            .find(|&i| decode_opcode(i as u8) == VmOpcode::FswapR)
            .unwrap() as u8;

        execute_fpu_bitwise_instruction(&mut registers, instruction(opcode, 4)).unwrap();

        assert_eq!(registers.e[0].bits(), [0x4444, 0x3333]);
    }

    #[test]
    fn fscal_xors_both_lanes() {
        let mut registers = RegisterFile::new();
        registers.f[2] = FpuRegister::from_bits(0x3ff0000000000000, 0x4000000000000000);

        let opcode = (0u16..256)
            .find(|&i| decode_opcode(i as u8) == VmOpcode::FscalR)
            .unwrap() as u8;

        execute_fpu_bitwise_instruction(&mut registers, instruction(opcode, 2)).unwrap();

        assert_eq!(
            registers.f[2].bits(),
            [
                0x3ff0000000000000 ^ FSCAL_MASK,
                0x4000000000000000 ^ FSCAL_MASK,
            ]
        );
    }
}

#[cfg(test)]
mod official_reference_tests {
    use super::super::registers::FpuRegister;
    use super::*;
    use std::fs;

    const PATTERNS: [u64; 16] = [
        0x0000000000000000,
        0x8000000000000000,
        0x3ff0000000000000,
        0xbff0000000000000,
        0x4000000000000000,
        0xc000000000000000,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7ff8000000000001,
        0xfff8000000000001,
        0x0000000000000001,
        0x8000000000000001,
        0x0010000000000000,
        0x8010000000000000,
        0x7fefffffffffffff,
        0xffefffffffffffff,
    ];

    #[test]
    fn matches_official_randomx_fpu_bitwise_vectors() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/randomx_vm_fpu_bitwise.txt"
        );

        let content = fs::read_to_string(path).expect("No se encontraron los vectores FPU");

        let mut compared = 0usize;

        for (line_number, line) in content.lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(
                fields.len(),
                19,
                "Formato incorrecto en linea {}",
                line_number + 1
            );

            let opcode: u8 = fields[0].parse().unwrap();
            let dst: u8 = fields[1].parse().unwrap();
            let pattern: usize = fields[2].parse().unwrap();

            assert!(pattern < PATTERNS.len());

            assert!(matches!(
                decode_opcode(opcode),
                VmOpcode::FswapR | VmOpcode::FscalR
            ));

            let lo = PATTERNS[pattern];
            let hi = PATTERNS[(pattern + 5) % PATTERNS.len()];

            let mut registers = RegisterFile::new();

            for i in 0..4 {
                registers.f[i] = FpuRegister::from_bits(lo, hi);
                registers.e[i] = FpuRegister::from_bits(lo, hi);
            }

            let instruction = VmInstruction {
                opcode,
                dst,
                src: 0,
                modifier: 0,
                immediate: 0,
            };

            execute_fpu_bitwise_instruction(&mut registers, instruction).unwrap();

            for i in 0..4 {
                let actual = registers.f[i].bits();

                for lane in 0..2 {
                    let expected = u64::from_str_radix(fields[3 + i * 2 + lane], 16).unwrap();

                    assert_eq!(
                        actual[lane],
                        expected,
                        "FPU F{} lane {}: linea {}, opcode {}, dst {}, patron {}",
                        i,
                        lane,
                        line_number + 1,
                        opcode,
                        dst,
                        pattern
                    );
                }
            }

            for i in 0..4 {
                let actual = registers.e[i].bits();

                for lane in 0..2 {
                    let expected = u64::from_str_radix(fields[11 + i * 2 + lane], 16).unwrap();

                    assert_eq!(
                        actual[lane],
                        expected,
                        "FPU E{} lane {}: linea {}, opcode {}, dst {}, patron {}",
                        i,
                        lane,
                        line_number + 1,
                        opcode,
                        dst,
                        pattern
                    );
                }
            }

            compared += 1;
        }

        assert_eq!(compared, 256);

        println!(
            "RANDOMX FPU OFICIAL: {} vectores, {} comparaciones de 64 bits coinciden",
            compared,
            compared * 16
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod arithmetic_tests {
    use super::super::registers::FpuRegister;
    use super::*;

    fn opcode_for(target: VmOpcode) -> u8 {
        (0u16..256)
            .find(|&opcode| decode_opcode(opcode as u8) == target)
            .expect("Opcode no encontrado") as u8
    }

    fn instruction(opcode: u8, dst: u8, src: u8) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier: 0,
            immediate: 0,
        }
    }

    #[test]
    fn fadd_r_uses_f_and_a_registers() {
        let mut registers = RegisterFile::new();

        registers.f[2] = FpuRegister { lo: 1.5, hi: -2.0 };

        registers.a[1] = FpuRegister { lo: 2.5, hi: 1.0 };

        execute_fpu_arithmetic_instruction(
            &mut registers,
            instruction(opcode_for(VmOpcode::FaddR), 6, 5),
            0,
        )
        .unwrap();

        assert_eq!(
            registers.f[2].bits(),
            [4.0f64.to_bits(), (-1.0f64).to_bits()]
        );
        assert_eq!(registers.a[1].bits(), [2.5f64.to_bits(), 1.0f64.to_bits()]);
    }

    #[test]
    fn fsub_r_uses_f_and_a_registers() {
        let mut registers = RegisterFile::new();

        registers.f[3] = FpuRegister { lo: 5.0, hi: 3.0 };

        registers.a[2] = FpuRegister { lo: 2.0, hi: 4.0 };

        execute_fpu_arithmetic_instruction(
            &mut registers,
            instruction(opcode_for(VmOpcode::FsubR), 7, 6),
            0,
        )
        .unwrap();

        assert_eq!(
            registers.f[3].bits(),
            [3.0f64.to_bits(), (-1.0f64).to_bits()]
        );
    }

    #[test]
    fn fadd_r_respects_rounding_mode() {
        let mut registers = RegisterFile::new();

        registers.f[0] = FpuRegister { lo: 1.0, hi: 1.0 };

        registers.a[0] = FpuRegister {
            lo: f64::from_bits(0x3ca0000000000000),
            hi: f64::from_bits(0x3ca0000000000000),
        };

        execute_fpu_arithmetic_instruction(
            &mut registers,
            instruction(opcode_for(VmOpcode::FaddR), 0, 0),
            2,
        )
        .unwrap();

        assert_eq!(registers.f[0].lo.to_bits(), 0x3ff0000000000001);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod official_arithmetic_tests {
    use super::super::registers::FpuRegister;
    use super::*;
    use std::fs;

    const PATTERNS: [u64; 8] = [
        0x3ff0000000000000,
        0xbff0000000000000,
        0x4000000000000000,
        0xc000000000000000,
        0x3ca0000000000000,
        0xbca0000000000000,
        0x7fefffffffffffff,
        0x0010000000000000,
    ];

    #[test]
    fn matches_official_randomx_fpu_arithmetic() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/randomx_vm_fpu_arithmetic.txt"
        );

        let content = fs::read_to_string(path).unwrap();
        let mut compared = 0usize;

        for (line_number, line) in content.lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(fields.len(), 20);

            let opcode: u8 = fields[0].parse().unwrap();
            let mode: u32 = fields[1].parse().unwrap();
            let dst: u8 = fields[2].parse().unwrap();
            let src: u8 = fields[3].parse().unwrap();

            let expected_opcode = match opcode {
                124 => VmOpcode::FaddR,
                145 => VmOpcode::FsubR,
                _ => panic!("Opcode inesperado"),
            };

            assert_eq!(decode_opcode(opcode), expected_opcode);

            let mut registers = RegisterFile::new();

            for i in 0..4 {
                registers.f[i] = FpuRegister::from_bits(
                    PATTERNS[(dst as usize + i) % 8],
                    PATTERNS[(src as usize + i + 3) % 8],
                );

                registers.a[i] = FpuRegister::from_bits(
                    PATTERNS[(src as usize + i + 1) % 8],
                    PATTERNS[(dst as usize + i + 5) % 8],
                );
            }

            execute_fpu_arithmetic_instruction(
                &mut registers,
                VmInstruction {
                    opcode,
                    dst,
                    src,
                    modifier: 0,
                    immediate: 0,
                },
                mode,
            )
            .unwrap();

            for i in 0..8 {
                let actual = if i < 4 {
                    registers.f[i].bits()
                } else {
                    registers.a[i - 4].bits()
                };

                for lane in 0..2 {
                    let expected = u64::from_str_radix(fields[4 + i * 2 + lane], 16).unwrap();

                    assert_eq!(
                        actual[lane],
                        expected,
                        "Diferencia linea {}, opcode {}, modo {}, dst {}, src {}, registro {}, lane {}",
                        line_number + 1,
                        opcode,
                        mode,
                        dst,
                        src,
                        i,
                        lane
                    );
                }
            }

            compared += 1;
        }

        assert_eq!(compared, 512);

        println!(
            "RANDOMX FPU ARITMETICA: {} vectores, {} comparaciones binarias coinciden",
            compared,
            compared * 16
        );
    }
}

#[cfg(target_arch = "x86_64")]
pub fn execute_fpu_memory_instruction(
    registers: &mut RegisterFile,
    instruction: VmInstruction,
    scratchpad: &super::scratchpad::Scratchpad,
    rounding_mode: u32,
) -> Result<(), String> {
    if rounding_mode > 3 {
        return Err(format!("Modo de redondeo invalido: {}", rounding_mode));
    }

    let operation = decode_opcode(instruction.opcode);

    if !matches!(operation, VmOpcode::FaddM | VmOpcode::FsubM) {
        return Err(format!(
            "Operacion FPU de memoria no implementada: {:?}",
            operation
        ));
    }

    let dst = instruction.dst as usize % 4;
    let src = instruction.src as usize % 8;

    // FADD_M y FSUB_M usan exclusivamente L1 o L2.
    // No aplicamos la regla L3 de dst == src.
    let address = super::scratchpad::Scratchpad::address(
        registers.r[src],
        instruction.immediate,
        instruction.modifier,
        false,
    );

    // Dos enteros i32 con signo empaquetados en 64 bits.
    let packed = scratchpad.read_u64(address);

    let low = packed as u32 as i32;
    let high = (packed >> 32) as u32 as i32;

    // Toda conversion i32 -> f64 es exacta.
    let source = [low as f64, high as f64];

    let destination = registers.f[dst];
    let current = [destination.lo, destination.hi];

    let result = match operation {
        VmOpcode::FaddM => super::sse2::add_f64x2(current, source, rounding_mode),

        VmOpcode::FsubM => super::sse2::sub_f64x2(current, source, rounding_mode),

        _ => unreachable!(),
    };

    registers.f[dst] = super::registers::FpuRegister {
        lo: result[0],
        hi: result[1],
    };

    Ok(())
}

#[cfg(all(test, target_arch = "x86_64"))]
mod memory_fpu_tests {
    use super::super::registers::FpuRegister;
    use super::super::scratchpad::Scratchpad;
    use super::*;

    fn opcode_for(target: VmOpcode) -> u8 {
        (0u16..256)
            .find(|&op| decode_opcode(op as u8) == target)
            .expect("Opcode no encontrado") as u8
    }

    fn instruction(opcode: u8, dst: u8, src: u8, modifier: u8, immediate: u32) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier,
            immediate,
        }
    }

    #[test]
    fn fadd_m_converts_signed_i32() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[1] = 128;
        registers.f[2] = FpuRegister { lo: 10.0, hi: 20.0 };

        // low = -5, high = 7
        let packed = ((7u32 as u64) << 32) | ((-5i32 as u32) as u64);

        scratchpad.write_u64(128, packed);

        execute_fpu_memory_instruction(
            &mut registers,
            instruction(opcode_for(VmOpcode::FaddM), 6, 1, 0, 0),
            &scratchpad,
            0,
        )
        .unwrap();

        assert_eq!(registers.f[2].bits(), [5.0f64.to_bits(), 27.0f64.to_bits()]);
    }

    #[test]
    fn fsub_m_converts_signed_i32() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[3] = 256;
        registers.f[1] = FpuRegister {
            lo: 100.0,
            hi: -10.0,
        };

        // low = 25, high = -30
        let packed = (((-30i32 as u32) as u64) << 32) | 25u64;

        scratchpad.write_u64(256, packed);

        execute_fpu_memory_instruction(
            &mut registers,
            instruction(opcode_for(VmOpcode::FsubM), 5, 3, 0, 0),
            &scratchpad,
            0,
        )
        .unwrap();

        assert_eq!(
            registers.f[1].bits(),
            [75.0f64.to_bits(), 20.0f64.to_bits()]
        );
    }

    #[test]
    fn fadd_m_uses_l1_when_modifier_nonzero() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 0x4000;

        registers.f[0] = FpuRegister { lo: 1.0, hi: 2.0 };

        // Con modifier=1, 0x4000 se enmascara a 0
        scratchpad.write_u64(0, (4u64 << 32) | 3u64);

        execute_fpu_memory_instruction(
            &mut registers,
            instruction(opcode_for(VmOpcode::FaddM), 0, 0, 1, 0),
            &scratchpad,
            0,
        )
        .unwrap();

        assert_eq!(registers.f[0].bits(), [4.0f64.to_bits(), 6.0f64.to_bits()]);
    }

    #[test]
    fn fadd_m_uses_l2_when_modifier_zero() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 0x4000;

        registers.f[0] = FpuRegister { lo: 1.0, hi: 2.0 };

        scratchpad.write_u64(0x4000, (8u64 << 32) | 7u64);

        execute_fpu_memory_instruction(
            &mut registers,
            instruction(opcode_for(VmOpcode::FaddM), 0, 0, 0, 0),
            &scratchpad,
            0,
        )
        .unwrap();

        assert_eq!(registers.f[0].bits(), [8.0f64.to_bits(), 10.0f64.to_bits()]);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod official_memory_fpu_tests {
    use super::super::registers::FpuRegister;
    use super::super::scratchpad::{SCRATCHPAD_L3_SIZE, Scratchpad};
    use super::*;
    use std::fs;

    const PATTERNS: [u64; 8] = [
        0x3ff0000000000000,
        0xbff0000000000000,
        0x4000000000000000,
        0xc000000000000000,
        0x3ca0000000000000,
        0xbca0000000000000,
        0x7fefffffffffffff,
        0x0010000000000000,
    ];

    #[test]
    fn matches_official_randomx_fpu_memory() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/randomx_vm_fpu_memory.txt"
        );

        let content = fs::read_to_string(path).unwrap();

        let mut scratchpad = Scratchpad::new();

        for address in (0..SCRATCHPAD_L3_SIZE).step_by(8) {
            let mut bytes = [0u8; 8];

            for j in 0..8 {
                let i = address + j;
                bytes[j] = ((i * 131 + (i >> 7) + 17) & 255) as u8;
            }

            scratchpad.write_u64(address, u64::from_le_bytes(bytes));
        }

        let mut compared = 0usize;

        for (line_number, line) in content.lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(fields.len(), 14);

            let opcode: u8 = fields[0].parse().unwrap();
            let mode: u32 = fields[1].parse().unwrap();
            let modifier: u8 = fields[2].parse().unwrap();
            let dst: u8 = fields[3].parse().unwrap();
            let src: u8 = fields[4].parse().unwrap();
            let immediate: u32 = fields[5].parse().unwrap();

            let expected_opcode = match opcode {
                140 => VmOpcode::FaddM,
                161 => VmOpcode::FsubM,
                _ => panic!("Opcode inesperado"),
            };

            assert_eq!(decode_opcode(opcode), expected_opcode);

            let mut registers = RegisterFile::new();

            for i in 0..8 {
                registers.r[i] =
                    0x123456789abcdef0u64.wrapping_add((i as u64).wrapping_mul(0x1111111111111111));
            }

            for i in 0..4 {
                registers.f[i] = FpuRegister::from_bits(
                    PATTERNS[(dst as usize + i) % 8],
                    PATTERNS[(src as usize + i + 3) % 8],
                );
            }

            execute_fpu_memory_instruction(
                &mut registers,
                VmInstruction {
                    opcode,
                    dst,
                    src,
                    modifier,
                    immediate,
                },
                &scratchpad,
                mode,
            )
            .unwrap();

            for i in 0..4 {
                let actual = registers.f[i].bits();

                for lane in 0..2 {
                    let expected = u64::from_str_radix(fields[6 + i * 2 + lane], 16).unwrap();

                    assert_eq!(
                        actual[lane],
                        expected,
                        "Diferencia linea {}, opcode {}, modo {}, modifier {}, dst {}, src {}, imm {}, registro {}, lane {}",
                        line_number + 1,
                        opcode,
                        mode,
                        modifier,
                        dst,
                        src,
                        immediate,
                        i,
                        lane
                    );
                }
            }

            compared += 1;
        }

        assert_eq!(compared, 8192);

        println!(
            "RANDOMX FPU MEMORIA: {} vectores, {} comparaciones binarias coinciden",
            compared,
            compared * 8
        );
    }
}

#[cfg(target_arch = "x86_64")]
pub fn execute_fpu_extended_instruction(
    registers: &mut RegisterFile,
    instruction: VmInstruction,
    rounding_mode: u32,
) -> Result<(), String> {
    if rounding_mode > 3 {
        return Err(format!("Modo de redondeo invalido: {}", rounding_mode));
    }

    let operation = decode_opcode(instruction.opcode);
    let dst = instruction.dst as usize % 4;

    match operation {
        VmOpcode::FmulR => {
            let src = instruction.src as usize % 4;

            let destination = registers.e[dst];
            let source = registers.a[src];

            let result = super::sse2::mul_f64x2(
                [destination.lo, destination.hi],
                [source.lo, source.hi],
                rounding_mode,
            );

            registers.e[dst] = super::registers::FpuRegister {
                lo: result[0],
                hi: result[1],
            };
        }

        VmOpcode::FsqrtR => {
            let destination = registers.e[dst];

            let result = super::sse2::sqrt_f64x2([destination.lo, destination.hi], rounding_mode);

            registers.e[dst] = super::registers::FpuRegister {
                lo: result[0],
                hi: result[1],
            };
        }

        _ => {
            return Err(format!(
                "Operacion FPU extendida no implementada: {:?}",
                operation
            ));
        }
    }

    Ok(())
}

#[cfg(all(test, target_arch = "x86_64"))]
mod extended_fpu_tests {
    use super::super::registers::FpuRegister;
    use super::*;

    #[test]
    fn fmul_r_uses_e_and_a_registers() {
        let mut registers = RegisterFile::new();

        registers.e[2] = FpuRegister { lo: 2.0, hi: -3.0 };

        registers.a[1] = FpuRegister { lo: 4.0, hi: 5.0 };

        execute_fpu_extended_instruction(
            &mut registers,
            VmInstruction {
                opcode: 172,
                dst: 6,
                src: 5,
                modifier: 0,
                immediate: 0,
            },
            0,
        )
        .unwrap();

        assert_eq!(
            registers.e[2].bits(),
            [8.0f64.to_bits(), (-15.0f64).to_bits()]
        );
    }

    #[test]
    fn fsqrt_r_uses_e_registers() {
        let mut registers = RegisterFile::new();

        registers.e[3] = FpuRegister { lo: 4.0, hi: 9.0 };

        execute_fpu_extended_instruction(
            &mut registers,
            VmInstruction {
                opcode: 208,
                dst: 7,
                src: 0,
                modifier: 0,
                immediate: 0,
            },
            0,
        )
        .unwrap();

        assert_eq!(registers.e[3].bits(), [2.0f64.to_bits(), 3.0f64.to_bits()]);
    }

    #[test]
    fn extended_fpu_rejects_wrong_opcode() {
        let mut registers = RegisterFile::new();

        let result = execute_fpu_extended_instruction(
            &mut registers,
            VmInstruction {
                opcode: 140,
                dst: 0,
                src: 0,
                modifier: 0,
                immediate: 0,
            },
            0,
        );

        assert!(result.is_err());
    }

    #[test]
    fn extended_fpu_rejects_invalid_rounding() {
        let mut registers = RegisterFile::new();

        let result = execute_fpu_extended_instruction(
            &mut registers,
            VmInstruction {
                opcode: 172,
                dst: 0,
                src: 0,
                modifier: 0,
                immediate: 0,
            },
            4,
        );

        assert!(result.is_err());
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod official_extended_fpu_tests {
    use super::super::registers::FpuRegister;
    use super::*;

    const PATTERNS: [u64; 8] = [
        0x3ff0000000000000,
        0xbff0000000000000,
        0x4000000000000000,
        0xc000000000000000,
        0x3ca0000000000000,
        0xbca0000000000000,
        0x7fefffffffffffff,
        0x0010000000000000,
    ];

    #[test]
    fn matches_official_randomx_fpu_extended() {
        let content = include_str!("../../tests/vectors/randomx_vm_fpu_extended.txt");

        let mut vectors = 0usize;

        for (line_number, line) in content.lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(fields.len(), 20);

            let opcode: u8 = fields[0].parse().unwrap();
            let mode: u32 = fields[1].parse().unwrap();
            let dst: u8 = fields[2].parse().unwrap();
            let src: u8 = fields[3].parse().unwrap();

            let expected_opcode = match opcode {
                172 => VmOpcode::FmulR,
                208 => VmOpcode::FsqrtR,
                _ => panic!("Opcode inesperado"),
            };

            assert_eq!(decode_opcode(opcode), expected_opcode);

            let mut registers = RegisterFile::new();

            for i in 0..4 {
                registers.e[i] = FpuRegister::from_bits(
                    PATTERNS[(dst as usize + i) % 8],
                    PATTERNS[(src as usize + i + 3) % 8],
                );

                registers.a[i] = FpuRegister::from_bits(
                    PATTERNS[(src as usize + i + 1) % 8],
                    PATTERNS[(dst as usize + i + 5) % 8],
                );
            }

            execute_fpu_extended_instruction(
                &mut registers,
                VmInstruction {
                    opcode,
                    dst,
                    src,
                    modifier: 0,
                    immediate: 0,
                },
                mode,
            )
            .unwrap();

            for i in 0..4 {
                let actual_e = registers.e[i].bits();
                let actual_a = registers.a[i].bits();

                for lane in 0..2 {
                    let expected_e = u64::from_str_radix(fields[4 + i * 2 + lane], 16).unwrap();

                    let expected_a = u64::from_str_radix(fields[12 + i * 2 + lane], 16).unwrap();

                    assert_eq!(
                        actual_e[lane],
                        expected_e,
                        "E: linea {}, opcode {}, modo {}, dst {}, src {}, reg {}, lane {}",
                        line_number + 1,
                        opcode,
                        mode,
                        dst,
                        src,
                        i,
                        lane
                    );

                    assert_eq!(
                        actual_a[lane],
                        expected_a,
                        "A: linea {}, opcode {}, modo {}, dst {}, src {}, reg {}, lane {}",
                        line_number + 1,
                        opcode,
                        mode,
                        dst,
                        src,
                        i,
                        lane
                    );
                }
            }

            vectors += 1;
        }

        assert_eq!(vectors, 512);

        println!(
            "RANDOMX FPU EXTENDIDA: {} vectores, {} comparaciones binarias coinciden",
            vectors,
            vectors * 16
        );
    }
}

// RandomX: virtual_machine.cpp / getFloatMask
pub const DYNAMIC_MANTISSA_MASK: u64 = (1u64 << 56) - 1;

pub fn get_float_mask(entropy: u64) -> u64 {
    let exponent = (0x300u64 | ((entropy >> 60) << 4)) << 52;
    (entropy & ((1u64 << 22) - 1)) | exponent
}

pub fn get_program_e_masks(entropy: &[u64; 16]) -> [u64; 2] {
    [get_float_mask(entropy[14]), get_float_mask(entropy[15])]
}

#[cfg(target_arch = "x86_64")]
pub fn execute_fdiv_m(
    registers: &mut RegisterFile,
    instruction: VmInstruction,
    scratchpad: &super::scratchpad::Scratchpad,
    rounding_mode: u32,
    e_masks: [u64; 2],
) -> Result<(), String> {
    if decode_opcode(instruction.opcode) != VmOpcode::FdivM {
        return Err(format!(
            "Opcode incorrecto para FDIV_M: {}",
            instruction.opcode
        ));
    }

    if rounding_mode > 3 {
        return Err(format!("Modo de redondeo invalido: {}", rounding_mode));
    }

    let dst = instruction.dst as usize % 4;
    let src = instruction.src as usize % 8;

    let address = super::scratchpad::Scratchpad::address(
        registers.r[src],
        instruction.immediate,
        instruction.modifier,
        false,
    );

    let packed = scratchpad.read_u64(address);

    // Dos enteros de 32 bits con signo, en orden little-endian.
    let low = (packed as u32 as i32) as f64;
    let high = ((packed >> 32) as u32 as i32) as f64;

    // Aplicar las máscaras sobre los bits IEEE-754,
    // no sobre los valores numéricos.
    let divisor = [
        f64::from_bits((low.to_bits() & DYNAMIC_MANTISSA_MASK) | e_masks[0]),
        f64::from_bits((high.to_bits() & DYNAMIC_MANTISSA_MASK) | e_masks[1]),
    ];

    let original = registers.e[dst];

    let result = super::sse2::div_f64x2([original.lo, original.hi], divisor, rounding_mode);

    registers.e[dst] = super::registers::FpuRegister {
        lo: result[0],
        hi: result[1],
    };

    Ok(())
}

#[cfg(all(test, target_arch = "x86_64"))]
mod fdiv_m_tests {
    use super::*;

    #[test]
    fn float_mask_from_entropy() {
        assert_eq!(get_float_mask(0), 0x3000000000000000);

        assert_eq!(get_float_mask(u64::MAX), 0x3f000000003fffff);
    }

    #[test]
    fn program_masks_use_entropy_14_and_15() {
        let mut entropy = [0u64; 16];

        entropy[14] = 0;
        entropy[15] = u64::MAX;

        assert_eq!(
            get_program_e_masks(&entropy),
            [0x3000000000000000, 0x3f000000003fffff,]
        );
    }

    #[test]
    fn fdiv_m_uses_masked_memory_divisor() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = super::super::scratchpad::Scratchpad::new();

        registers.r[0] = 0;
        registers.e[0] = super::super::registers::FpuRegister { lo: 8.0, hi: 16.0 };

        // Dos enteros de 32 bits: -2 y 4.
        let packed = (4u64 << 32) | (0xffff_fffeu64);

        scratchpad.write_u64(0, packed);

        let instruction = VmInstruction {
            opcode: 204,
            dst: 0,
            src: 0,
            modifier: 0,
            immediate: 0,
        };

        let masks = get_program_e_masks(&[0u64; 16]);

        let low = (-2.0f64).to_bits();
        let high = 4.0f64.to_bits();

        let expected_divisors = [
            f64::from_bits((low & DYNAMIC_MANTISSA_MASK) | masks[0]),
            f64::from_bits((high & DYNAMIC_MANTISSA_MASK) | masks[1]),
        ];

        let expected = super::super::sse2::div_f64x2([8.0, 16.0], expected_divisors, 0);

        execute_fdiv_m(&mut registers, instruction, &scratchpad, 0, masks).unwrap();

        assert_eq!(
            registers.e[0].bits(),
            [expected[0].to_bits(), expected[1].to_bits()]
        );
    }

    #[test]
    fn fdiv_m_rejects_wrong_opcode() {
        let mut registers = RegisterFile::new();
        let scratchpad = super::super::scratchpad::Scratchpad::new();

        let result = execute_fdiv_m(
            &mut registers,
            VmInstruction {
                opcode: 172,
                dst: 0,
                src: 0,
                modifier: 0,
                immediate: 0,
            },
            &scratchpad,
            0,
            [0; 2],
        );

        assert!(result.is_err());
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod official_fdiv_tests {
    use super::super::registers::FpuRegister;
    use super::super::scratchpad::Scratchpad;
    use super::*;

    const PATTERNS: [u64; 8] = [
        0x3ff0000000000000,
        0xbff0000000000000,
        0x4000000000000000,
        0xc000000000000000,
        0x3ca0000000000000,
        0xbca0000000000000,
        0x4024000000000000,
        0xc024000000000000,
    ];

    #[test]
    fn matches_official_randomx_fdiv() {
        let content = include_str!("../../tests/vectors/randomx_vm_fdiv.txt");

        let entropy_cases = [[0u64, u64::MAX], [0x123456789abcdef0, 0xfedcba9876543210]];

        let mut scratchpad = Scratchpad::new();

        for address in (0..2 * 1024 * 1024).step_by(8) {
            let mut bytes = [0u8; 8];

            for (offset, byte) in bytes.iter_mut().enumerate() {
                let i = address + offset;
                *byte = ((i * 131 + (i >> 7) + 17) & 255) as u8;
            }

            scratchpad.write_u64(address, u64::from_le_bytes(bytes));
        }

        let mut vectors = 0usize;

        for (line_number, line) in content.lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(fields.len(), 14);

            let mask_case: usize = fields[0].parse().unwrap();
            let mode: u32 = fields[1].parse().unwrap();
            let modifier: u8 = fields[2].parse().unwrap();
            let dst: u8 = fields[3].parse().unwrap();
            let src: u8 = fields[4].parse().unwrap();
            let immediate: u32 = fields[5].parse().unwrap();

            let mut registers = RegisterFile::new();

            for i in 0..8 {
                registers.r[i] =
                    0x123456789abcdef0u64.wrapping_add((i as u64).wrapping_mul(0x1111111111111111));
            }

            for i in 0..4 {
                registers.e[i] = FpuRegister::from_bits(
                    PATTERNS[(dst as usize + i) % 8],
                    PATTERNS[(src as usize + i + 3) % 8],
                );
            }

            let mut entropy = [0u64; 16];
            entropy[14] = entropy_cases[mask_case][0];
            entropy[15] = entropy_cases[mask_case][1];

            execute_fdiv_m(
                &mut registers,
                VmInstruction {
                    opcode: 204,
                    dst,
                    src,
                    modifier,
                    immediate,
                },
                &scratchpad,
                mode,
                get_program_e_masks(&entropy),
            )
            .unwrap();

            for i in 0..4 {
                let actual = registers.e[i].bits();

                for lane in 0..2 {
                    let expected = u64::from_str_radix(fields[6 + i * 2 + lane], 16).unwrap();

                    assert_eq!(
                        actual[lane],
                        expected,
                        "FDIV_M: linea {}, mascara {}, modo {}, mod {}, dst {}, src {}, imm {}, E{}, lane {}",
                        line_number + 1,
                        mask_case,
                        mode,
                        modifier,
                        dst,
                        src,
                        immediate,
                        i,
                        lane
                    );
                }
            }

            vectors += 1;
        }

        assert_eq!(vectors, 8192);

        println!(
            "RANDOMX FDIV_M: {} vectores, {} comparaciones binarias coinciden",
            vectors,
            vectors * 8
        );
    }
}
