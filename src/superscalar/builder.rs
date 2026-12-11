use super::format::RawInstruction;
use crate::crypto::blake2_generator::Blake2Generator;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltInstruction {
    pub raw: RawInstruction,
    pub group: i32,
    pub group_parameter: i64,
    pub group_parameter_is_source: bool,
    pub can_reuse: bool,
}

pub fn create_built_instruction(
    generator: &mut Blake2Generator,
    slot_size: u8,
    fetch_type: usize,
    is_last: bool,
) -> Result<BuiltInstruction, String> {
    let opcode = select_opcode(generator, slot_size, fetch_type, is_last)?;

    let mut modifier = 0u8;
    let mut immediate = 0u32;
    let mut group_parameter = -1i64;

    match opcode {
        2 => modifier = generator.get_byte(),

        4 => loop {
            immediate = (generator.get_byte() & 63) as u32;
            if immediate != 0 {
                break;
            }
        },

        5..=10 => immediate = generator.get_u32(),

        11 | 12 => {
            group_parameter = generator.get_u32() as i64;
        }

        13 => loop {
            immediate = generator.get_u32();
            if immediate != 0 && !immediate.is_power_of_two() {
                break;
            }
        },

        _ => {}
    }

    let group = match opcode {
        0 | 2 => 2,
        5 | 7 | 9 => 5,
        6 | 8 | 10 => 6,
        _ => opcode as i32,
    };

    Ok(BuiltInstruction {
        raw: RawInstruction {
            opcode,
            dst: 0,
            src: 0,
            modifier,
            immediate,
        },
        group,
        group_parameter,
        group_parameter_is_source: matches!(opcode, 0 | 1 | 2 | 3),
        can_reuse: matches!(opcode, 11 | 12),
    })
}

/// Selecciona el opcode de acuerdo con el slot del
/// decodificador superscalar de RandomX.
pub fn select_opcode(
    generator: &mut Blake2Generator,
    slot_size: u8,
    fetch_type: usize,
    is_last: bool,
) -> Result<u8, String> {
    let opcode = match slot_size {
        3 => {
            let choice = generator.get_byte();

            if is_last {
                match choice & 3 {
                    0 => 0,  // ISUB_R
                    1 => 1,  // IXOR_R
                    2 => 11, // IMULH_R
                    _ => 12, // ISMULH_R
                }
            } else if choice & 1 == 0 {
                0
            } else {
                1
            }
        }

        4 => {
            if fetch_type == 4 && !is_last {
                3 // IMUL_R, sin consumir byte
            } else if generator.get_byte() & 1 == 0 {
                4 // IROR_C
            } else {
                2 // IADD_RS
            }
        }

        7 => {
            if generator.get_byte() & 1 == 0 {
                6
            } else {
                5
            }
        }

        8 => {
            if generator.get_byte() & 1 == 0 {
                8
            } else {
                7
            }
        }

        9 => {
            if generator.get_byte() & 1 == 0 {
                10
            } else {
                9
            }
        }

        10 => 13, // IMUL_RCP, sin consumir byte

        _ => return Err(format!("Slot inválido: {slot_size}")),
    };

    Ok(opcode)
}

/// Construye la parte aleatoria de una instrucción.
/// Los registros se asignarán posteriormente.
pub fn create_instruction(
    generator: &mut Blake2Generator,
    slot_size: u8,
    fetch_type: usize,
    is_last: bool,
) -> Result<RawInstruction, String> {
    let opcode = select_opcode(generator, slot_size, fetch_type, is_last)?;

    let mut modifier = 0u8;
    let mut immediate = 0u32;

    match opcode {
        2 => {
            modifier = generator.get_byte();
        }

        4 => loop {
            immediate = (generator.get_byte() & 63) as u32;
            if immediate != 0 {
                break;
            }
        },

        5..=10 => {
            immediate = generator.get_u32();
        }

        11 | 12 => {
            // RandomX consume este u32 como opGroupPar.
            // No forma parte del imm32 serializado.
            let _group_parameter = generator.get_u32();
            immediate = 0;
        }

        13 => loop {
            immediate = generator.get_u32();

            if immediate != 0 && !immediate.is_power_of_two() {
                break;
            }
        },

        _ => {}
    }

    Ok(RawInstruction {
        opcode,
        dst: 0,
        src: 0,
        modifier,
        immediate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_decoder_slots_are_supported() {
        for size in [3, 4, 7, 8, 9, 10] {
            let mut generator = Blake2Generator::new(b"DEEPHASH", 0);

            let instruction = create_instruction(&mut generator, size, 0, true).unwrap();

            assert!(instruction.opcode < 14);
        }
    }

    #[test]
    fn rejects_unknown_slot() {
        let mut generator = Blake2Generator::new(b"DEEPHASH", 0);

        assert!(create_instruction(&mut generator, 5, 0, false).is_err());
    }

    #[test]
    fn multiplication_buffer_uses_imul() {
        let mut generator = Blake2Generator::new(b"DEEPHASH", 0);

        let instruction = create_instruction(&mut generator, 4, 4, false).unwrap();

        assert_eq!(instruction.opcode, 3);
    }

    #[test]
    fn reciprocal_immediate_is_valid() {
        let mut generator = Blake2Generator::new(b"DEEPHASH", 0);

        for _ in 0..100 {
            let instruction = create_instruction(&mut generator, 10, 5, true).unwrap();

            assert_eq!(instruction.opcode, 13);
            assert_ne!(instruction.immediate, 0);
            assert!(!instruction.immediate.is_power_of_two());
        }
    }

    #[test]
    fn construction_is_deterministic() {
        let mut a = Blake2Generator::new(b"test key 000", 0);
        let mut b = Blake2Generator::new(b"test key 000", 0);

        for _ in 0..100 {
            let x = create_instruction(&mut a, 3, 1, true).unwrap();
            let y = create_instruction(&mut b, 3, 1, true).unwrap();

            assert_eq!(x, y);
        }
    }

    #[test]
    fn forced_imul_consumes_no_randomness() {
        let mut a = Blake2Generator::new(b"DEEPHASH", 0);
        let mut b = Blake2Generator::new(b"DEEPHASH", 0);

        let instruction = create_instruction(&mut a, 4, 4, false).unwrap();

        assert_eq!(instruction.opcode, 3);
        assert_eq!(a.get_u32(), b.get_u32());
    }
}
