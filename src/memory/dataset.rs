use crate::memory::argon2d::Argon2Block;
use crate::superscalar::execute::{Instruction, execute_instruction, execute_program};
use crate::superscalar::generator::{GeneratedProgram, calculate_address_register};
use crate::superscalar::reciprocal::randomx_reciprocal;

pub(crate) const SUPERSCALAR_MUL0: u64 = 6364136223846793005;

pub(crate) const SUPERSCALAR_ADDS: [u64; 7] = [
    9298411001130361340,
    12065312585734608966,
    9306329213124626780,
    5281919268842080866,
    10536153434571861004,
    3398623926847679864,
    9549104520008361294,
];

pub struct PreparedSuperscalarProgram {
    pub instructions: Vec<Instruction>,
    pub reciprocals: Vec<Option<u64>>,
    pub address_register: usize,
}

pub fn prepare_superscalar_programs(
    programs: &[GeneratedProgram],
) -> Result<Vec<PreparedSuperscalarProgram>, String> {
    let mut prepared = Vec::with_capacity(programs.len());

    for program in programs {
        let mut instructions = Vec::with_capacity(program.instructions.len());
        let mut reciprocals = Vec::with_capacity(program.instructions.len());

        for raw in &program.instructions {
            instructions.push(raw.to_instruction()?);

            reciprocals.push(if raw.opcode == 13 {
                Some(randomx_reciprocal(raw.immediate))
            } else {
                None
            });
        }

        prepared.push(PreparedSuperscalarProgram {
            instructions,
            reciprocals,
            address_register: calculate_address_register(&program.instructions),
        });
    }

    Ok(prepared)
}

pub fn init_dataset_item_prepared(
    cache: &[Argon2Block],
    programs: &[PreparedSuperscalarProgram],
    item_number: u64,
) -> Result<[u64; 8], String> {
    if cache.len() != 262_144 || programs.len() != 8 {
        return Err("Configuración RandomX inválida".into());
    }

    let initial = item_number.wrapping_add(1).wrapping_mul(SUPERSCALAR_MUL0);

    let mut registers = [0u64; 8];
    registers[0] = initial;

    for (i, &constant) in SUPERSCALAR_ADDS.iter().enumerate() {
        registers[i + 1] = initial ^ constant;
    }

    let mut register_value = item_number;
    let cache_mask = (cache.len() * 1024 / 64 - 1) as u64;

    for program in programs {
        let line_index = (register_value & cache_mask) as usize;
        let block_index = line_index / 16;
        let word_offset = (line_index % 16) * 8;

        let mix_block = &cache[block_index][word_offset..word_offset + 8];

        execute_program(&mut registers, &program.instructions, &program.reciprocals);

        for i in 0..8 {
            registers[i] ^= mix_block[i];
        }

        register_value = registers[program.address_register];
    }

    Ok(registers)
}

pub fn init_dataset_item(
    cache: &[Argon2Block],
    programs: &[GeneratedProgram],
    item_number: u64,
) -> Result<[u64; 8], String> {
    if cache.len() != 262_144 {
        return Err("RandomX requiere 262144 bloques de caché".into());
    }

    if programs.len() != 8 {
        return Err("RandomX requiere exactamente 8 programas".into());
    }

    let initial = item_number.wrapping_add(1).wrapping_mul(SUPERSCALAR_MUL0);

    let mut registers = [0u64; 8];
    registers[0] = initial;

    for (i, &constant) in SUPERSCALAR_ADDS.iter().enumerate() {
        registers[i + 1] = initial ^ constant;
    }

    let mut register_value = item_number;
    let cache_mask = (cache.len() * 1024 / 64 - 1) as u64;

    for program in programs {
        let line_index = (register_value & cache_mask) as usize;
        let block_index = line_index / 16;
        let word_offset = (line_index % 16) * 8;

        let mix_block = &cache[block_index][word_offset..word_offset + 8];

        for raw in &program.instructions {
            let instruction = raw.to_instruction()?;

            let reciprocal = if raw.opcode == 13 {
                Some(randomx_reciprocal(raw.immediate))
            } else {
                None
            };

            execute_instruction(&mut registers, instruction, reciprocal);
        }

        for i in 0..8 {
            registers[i] ^= mix_block[i];
        }

        let address = calculate_address_register(&program.instructions);

        register_value = registers[address];
    }

    Ok(registers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_incomplete_cache() {
        assert!(init_dataset_item(&[], &[], 0).is_err());
    }
}

#[cfg(test)]
mod official_dataset_tests {
    use super::*;
    use crate::crypto::blake2_generator::Blake2Generator;
    use crate::memory::cache::generate_cache;
    use crate::superscalar::generator::generate_superscalar;

    #[test]
    #[ignore = "Genera la caché RandomX completa de 256 MiB"]
    fn matches_randomx_official_dataset_items() {
        let key = b"test key 000";

        println!("Generando caché Argon2d...");
        let cache = generate_cache(key, 262_144, 3);

        println!("Generando 8 programas superscalar...");
        let mut generator = Blake2Generator::new(key, 0);
        let mut programs = Vec::with_capacity(8);

        for index in 0..8 {
            let program =
                generate_superscalar(&mut generator).expect("No se pudo generar el programa");

            let address = calculate_address_register(&program.instructions);

            println!(
                "Programa {}: {} instrucciones, registro R{}",
                index,
                program.instructions.len(),
                address
            );

            programs.push(program);
        }

        let vectors = include_str!("../../tests/vectors/randomx_dataset_full.txt");

        let mut checked_items = 0;

        for line in vectors.lines().filter(|line| !line.trim().is_empty()) {
            let columns: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(columns.len(), 9, "Vector oficial incompleto");

            let index: u64 = columns[0].parse().expect("Indice invalido");

            let mut expected = [0u64; 8];

            for i in 0..8 {
                expected[i] =
                    u64::from_str_radix(columns[i + 1], 16).expect("Valor hexadecimal invalido");
            }

            let actual =
                init_dataset_item(&cache, &programs, index).expect("Error al generar elemento");

            for i in 0..8 {
                assert_eq!(
                    actual[i], expected[i],
                    "Diferencia en Dataset Item {}, registro R{}",
                    index, i
                );
            }

            println!("Dataset {:>8}: 64/64 bytes coinciden", index);

            checked_items += 1;
        }

        assert_eq!(checked_items, 4, "Se esperaban cuatro elementos");

        println!("DATASET: 256/256 bytes oficiales coinciden");
    }
}
