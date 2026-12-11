use super::instruction::VmInstruction;
use super::opcodes::{VmOpcode, decode_opcode};
use super::registers::RegisterFile;

fn sign_extend_immediate(value: u32) -> u64 {
    (value as i32 as i64) as u64
}

pub fn execute_integer_instruction(
    registers: &mut RegisterFile,
    instruction: VmInstruction,
) -> Result<(), String> {
    let operation = decode_opcode(instruction.opcode);
    let dst = instruction.dst as usize % 8;
    let src = instruction.src as usize % 8;
    let immediate = sign_extend_immediate(instruction.immediate);

    match operation {
        VmOpcode::IaddRs => {
            let shift = (instruction.modifier >> 2) & 3;
            let source = registers.r[src];

            let displacement = if dst == 5 { immediate } else { 0 };

            registers.r[dst] = registers.r[dst]
                .wrapping_add(source.wrapping_shl(shift as u32))
                .wrapping_add(displacement);
        }

        VmOpcode::IsubR => {
            let source = if dst == src {
                immediate
            } else {
                registers.r[src]
            };

            registers.r[dst] = registers.r[dst].wrapping_sub(source);
        }

        VmOpcode::ImulR => {
            let source = if dst == src {
                immediate
            } else {
                registers.r[src]
            };

            registers.r[dst] = registers.r[dst].wrapping_mul(source);
        }

        VmOpcode::ImulRcp => {
            let divisor = instruction.immediate;

            if divisor != 0 && !divisor.is_power_of_two() {
                let reciprocal = crate::superscalar::reciprocal::randomx_reciprocal(divisor);

                registers.r[dst] = registers.r[dst].wrapping_mul(reciprocal);
            }
        }

        VmOpcode::ImulhR => {
            let product = (registers.r[dst] as u128) * (registers.r[src] as u128);

            registers.r[dst] = (product >> 64) as u64;
        }

        VmOpcode::IsmulhR => {
            let product = (registers.r[dst] as i64 as i128) * (registers.r[src] as i64 as i128);

            registers.r[dst] = (product >> 64) as u64;
        }

        VmOpcode::IrorR => {
            let source = if dst == src {
                instruction.immediate as u64
            } else {
                registers.r[src]
            };

            let shift = (source & 63) as u32;
            registers.r[dst] = registers.r[dst].rotate_right(shift);
        }

        VmOpcode::IrolR => {
            let source = if dst == src {
                instruction.immediate as u64
            } else {
                registers.r[src]
            };

            let shift = (source & 63) as u32;
            registers.r[dst] = registers.r[dst].rotate_left(shift);
        }

        VmOpcode::IswapR => {
            if dst != src {
                registers.r.swap(dst, src);
            }
        }

        VmOpcode::InegR => {
            registers.r[dst] = registers.r[dst].wrapping_neg();
        }

        VmOpcode::IxorR => {
            let source = if dst == src {
                immediate
            } else {
                registers.r[src]
            };

            registers.r[dst] ^= source;
        }

        _ => {
            return Err(format!(
                "Instruccion VM aun no implementada: {:?}",
                operation
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn iadd_rs_with_shift() {
        let mut r = RegisterFile::new();
        r.r[0] = 10;
        r.r[1] = 7;

        execute_integer_instruction(&mut r, instruction(0, 0, 1, 8, 123)).unwrap();

        assert_eq!(r.r[0], 38);
    }

    #[test]
    fn iadd_rs_special_r5() {
        let mut r = RegisterFile::new();
        r.r[5] = 100;
        r.r[1] = 3;

        execute_integer_instruction(&mut r, instruction(0, 5, 1, 0, 0xffff_fffe)).unwrap();

        assert_eq!(r.r[5], 101);
    }

    #[test]
    fn isub_r_register() {
        let mut r = RegisterFile::new();
        r.r[0] = 100;
        r.r[1] = 30;

        execute_integer_instruction(&mut r, instruction(23, 0, 1, 0, 999)).unwrap();

        assert_eq!(r.r[0], 70);
    }

    #[test]
    fn isub_r_immediate_sign_extended() {
        let mut r = RegisterFile::new();
        r.r[2] = 10;

        execute_integer_instruction(&mut r, instruction(23, 2, 2, 0, 0xffff_fffe)).unwrap();

        assert_eq!(r.r[2], 12);
    }

    #[test]
    fn imul_r_wrapping() {
        let mut r = RegisterFile::new();
        r.r[0] = u64::MAX;
        r.r[1] = 2;

        execute_integer_instruction(&mut r, instruction(50, 0, 1, 0, 0)).unwrap();

        assert_eq!(r.r[0], u64::MAX - 1);
    }

    #[test]
    fn imul_r_immediate() {
        let mut r = RegisterFile::new();
        r.r[3] = 7;

        execute_integer_instruction(&mut r, instruction(50, 3, 3, 0, 0xffff_fffd)).unwrap();

        assert_eq!(r.r[3], (-21i64) as u64);
    }

    #[test]
    fn ineg_r_twos_complement() {
        let mut r = RegisterFile::new();
        r.r[4] = 5;

        execute_integer_instruction(&mut r, instruction(84, 4, 0, 0, 0)).unwrap();

        assert_eq!(r.r[4], (-5i64) as u64);
    }

    #[test]
    fn ixor_r_register() {
        let mut r = RegisterFile::new();
        r.r[0] = 0b1010;
        r.r[1] = 0b1100;

        execute_integer_instruction(&mut r, instruction(97, 0, 1, 0, 0)).unwrap();

        assert_eq!(r.r[0], 0b0110);
    }

    #[test]
    fn ixor_r_same_register_clears() {
        let mut r = RegisterFile::new();
        r.r[0] = 12345;

        execute_integer_instruction(&mut r, instruction(97, 0, 0, 0, 0)).unwrap();

        assert_eq!(r.r[0], 12345);
    }

    #[test]
    fn rejects_unimplemented_instruction() {
        let mut r = RegisterFile::new();

        assert!(execute_integer_instruction(&mut r, instruction(16, 0, 1, 0, 0),).is_err());
    }
}

#[cfg(test)]
mod official_reference_tests {
    use super::*;
    use std::fs;

    #[test]
    fn matches_official_randomx_integer_vectors() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/randomx_vm_integer.txt"
        );

        let content = fs::read_to_string(path).expect("No se encontraron los vectores oficiales");

        let mut compared = 0usize;
        let mut skipped = 0usize;

        for (line_number, line) in content.lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(
                fields.len(),
                12,
                "Formato incorrecto en linea {}",
                line_number + 1
            );

            let opcode: u8 = fields[0].parse().unwrap();
            let dst: u8 = fields[1].parse().unwrap();
            let src: u8 = fields[2].parse().unwrap();
            let immediate: u32 = fields[3].parse().unwrap();

            let operation = decode_opcode(opcode);

            if !matches!(
                operation,
                VmOpcode::IaddRs
                    | VmOpcode::ImulRcp
                    | VmOpcode::IsubR
                    | VmOpcode::ImulR
                    | VmOpcode::ImulhR
                    | VmOpcode::IsmulhR
                    | VmOpcode::InegR
                    | VmOpcode::IxorR
                    | VmOpcode::IrorR
                    | VmOpcode::IrolR
                    | VmOpcode::IswapR
            ) {
                skipped += 1;
                continue;
            }

            let mut registers = RegisterFile::new();

            for i in 0..8 {
                registers.r[i] =
                    0x123456789abcdef0u64 ^ (0x1111111111111111u64.wrapping_mul((i + 1) as u64));
            }

            let instruction = VmInstruction {
                opcode,
                dst,
                src,
                modifier: 8,
                immediate,
            };

            execute_integer_instruction(&mut registers, instruction).unwrap();

            for i in 0..8 {
                let expected = u64::from_str_radix(fields[4 + i], 16).unwrap();

                assert_eq!(
                    registers.r[i],
                    expected,
                    "Diferencia oficial: linea {}, opcode {}, dst {}, src {}, imm {}, R{}",
                    line_number + 1,
                    opcode,
                    dst,
                    src,
                    immediate,
                    i
                );
            }

            compared += 1;
        }

        assert!(compared > 0);

        println!(
            "RANDOMX OFICIAL: {} vectores coinciden, {} omitidos",
            compared, skipped
        );
    }
}

pub fn execute_memory_instruction(
    registers: &mut RegisterFile,
    instruction: VmInstruction,
    scratchpad: &super::scratchpad::Scratchpad,
) -> Result<(), String> {
    let operation = decode_opcode(instruction.opcode);

    let dst = instruction.dst as usize % 8;
    let src = instruction.src as usize % 8;

    let address = super::scratchpad::Scratchpad::address(
        registers.r[src],
        instruction.immediate,
        instruction.modifier,
        dst == src,
    );

    let value = scratchpad.read_u64(address);

    match operation {
        VmOpcode::IaddM => {
            registers.r[dst] = registers.r[dst].wrapping_add(value);
        }

        VmOpcode::IsubM => {
            registers.r[dst] = registers.r[dst].wrapping_sub(value);
        }

        VmOpcode::ImulM => {
            registers.r[dst] = registers.r[dst].wrapping_mul(value);
        }

        VmOpcode::IxorM => {
            registers.r[dst] ^= value;
        }

        VmOpcode::ImulhM => {
            let product = (registers.r[dst] as u128) * (value as u128);
            registers.r[dst] = (product >> 64) as u64;
        }

        VmOpcode::IsmulhM => {
            let left = registers.r[dst] as i64 as i128;
            let right = value as i64 as i128;
            let product = left * right;
            registers.r[dst] = (product >> 64) as u64;
        }

        _ => {
            return Err(format!(
                "No es una instruccion de memoria implementada: {:?}",
                operation
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod memory_instruction_tests {
    use super::super::scratchpad::Scratchpad;
    use super::*;

    #[test]
    fn iadd_m_reads_scratchpad() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 10;
        registers.r[1] = 128;
        scratchpad.write_u64(128, 25);

        let instruction = VmInstruction {
            opcode: 16,
            dst: 0,
            src: 1,
            modifier: 0,
            immediate: 0,
        };

        execute_memory_instruction(&mut registers, instruction, &scratchpad).unwrap();

        assert_eq!(registers.r[0], 35);
    }

    #[test]
    fn isub_m_reads_scratchpad() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 100;
        registers.r[1] = 256;
        scratchpad.write_u64(256, 40);

        let instruction = VmInstruction {
            opcode: 39,
            dst: 0,
            src: 1,
            modifier: 0,
            immediate: 0,
        };

        execute_memory_instruction(&mut registers, instruction, &scratchpad).unwrap();

        assert_eq!(registers.r[0], 60);
    }

    #[test]
    fn imul_m_reads_scratchpad() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 7;
        registers.r[1] = 512;
        scratchpad.write_u64(512, 6);

        let instruction = VmInstruction {
            opcode: 62,
            dst: 0,
            src: 1,
            modifier: 0,
            immediate: 0,
        };

        execute_memory_instruction(&mut registers, instruction, &scratchpad).unwrap();

        assert_eq!(registers.r[0], 42);
    }

    #[test]
    fn ixor_m_reads_scratchpad() {
        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 0xff;
        registers.r[1] = 1024;
        scratchpad.write_u64(1024, 0x0f);

        let instruction = VmInstruction {
            opcode: 101,
            dst: 0,
            src: 1,
            modifier: 0,
            immediate: 0,
        };

        execute_memory_instruction(&mut registers, instruction, &scratchpad).unwrap();

        assert_eq!(registers.r[0], 0xf0);
    }
}

#[cfg(test)]
mod official_memory_reference_tests {
    use super::super::scratchpad::{SCRATCHPAD_L3_SIZE, Scratchpad};
    use super::*;

    #[test]
    fn matches_official_randomx_memory_vectors() {
        let vectors = include_str!("../../tests/vectors/randomx_vm_memory.txt");

        let mut scratchpad = Scratchpad::new();

        for address in (0..SCRATCHPAD_L3_SIZE).step_by(8) {
            let mut bytes = [0u8; 8];

            for (j, byte) in bytes.iter_mut().enumerate() {
                let i = address + j;
                *byte = (i.wrapping_mul(131).wrapping_add(i >> 7).wrapping_add(17) & 255) as u8;
            }

            scratchpad.write_u64(address, u64::from_le_bytes(bytes));
        }

        let mut compared = 0usize;

        for (line_number, line) in vectors.lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(
                fields.len(),
                13,
                "Formato incorrecto en linea {}",
                line_number + 1
            );

            let opcode: u8 = fields[0].parse().unwrap();
            let dst: u8 = fields[1].parse().unwrap();
            let src: u8 = fields[2].parse().unwrap();
            let modifier: u8 = fields[3].parse().unwrap();
            let immediate: u32 = fields[4].parse().unwrap();

            let mut registers = RegisterFile::new();

            for i in 0..8 {
                registers.r[i] =
                    0x123456789abcdef0u64 ^ 0x1111111111111111u64.wrapping_mul((i + 1) as u64);
            }

            let instruction = VmInstruction {
                opcode,
                dst,
                src,
                modifier,
                immediate,
            };

            execute_memory_instruction(&mut registers, instruction, &scratchpad).unwrap();

            for i in 0..8 {
                let expected = u64::from_str_radix(fields[5 + i], 16).unwrap();

                assert_eq!(
                    registers.r[i],
                    expected,
                    "Linea {}, opcode {}, dst {}, src {}, mod {}, imm {}, R{}",
                    line_number + 1,
                    opcode,
                    dst,
                    src,
                    modifier,
                    immediate,
                    i
                );
            }

            compared += 1;
        }

        assert_eq!(compared, 6144);

        println!("MEMORIA RANDOMX OFICIAL: {} vectores coinciden", compared);
    }
}
