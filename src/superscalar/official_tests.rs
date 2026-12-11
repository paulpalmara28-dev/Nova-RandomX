#[cfg(test)]
mod tests {
    use crate::superscalar::execute::execute_instruction;
    use crate::superscalar::format::RawInstruction;
    use crate::superscalar::reciprocal::randomx_reciprocal;

    #[test]
    fn matches_official_superscalar_execution() {
        let data = include_str!("../../tests/vectors/superscalar_execution.txt");

        let mut registers = [1u64, 2, 3, 4, 5, 6, 7, 8];
        let mut expected = None;
        let mut count = 0usize;
        let mut declared_size = None;

        for line in data.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();

            match parts.first().copied() {
                Some("SIZE") => {
                    declared_size = Some(parts[1].parse::<usize>().unwrap());
                }

                Some("INS") => {
                    assert_eq!(parts.len(), 6);

                    let raw = RawInstruction {
                        opcode: parts[1].parse().unwrap(),
                        dst: parts[2].parse().unwrap(),
                        src: parts[3].parse().unwrap(),
                        modifier: parts[4].parse().unwrap(),
                        immediate: parts[5].parse().unwrap(),
                    };

                    let instruction = raw.to_instruction().unwrap();

                    let reciprocal = if raw.opcode == 13 {
                        Some(randomx_reciprocal(raw.immediate))
                    } else {
                        None
                    };

                    execute_instruction(&mut registers, instruction, reciprocal);

                    count += 1;
                }

                Some("RESULT") => {
                    assert_eq!(parts.len(), 9);

                    let mut result = [0u64; 8];

                    for i in 0..8 {
                        result[i] = u64::from_str_radix(parts[i + 1], 16).unwrap();
                    }

                    expected = Some(result);
                }

                other => panic!("Línea inesperada: {other:?}"),
            }
        }

        assert_eq!(Some(count), declared_size);
        assert!(count > 0);
        assert_eq!(registers, expected.unwrap());
    }
}

#[cfg(test)]
mod multi_program_tests {
    use crate::superscalar::execute::execute_instruction;
    use crate::superscalar::format::RawInstruction;
    use crate::superscalar::reciprocal::randomx_reciprocal;

    fn parse_registers(parts: &[&str]) -> [u64; 8] {
        assert_eq!(parts.len(), 9);
        let mut result = [0u64; 8];

        for i in 0..8 {
            result[i] = u64::from_str_radix(parts[i + 1], 16).unwrap();
        }

        result
    }

    #[test]
    fn matches_ten_official_programs() {
        let data = include_str!("../../tests/vectors/superscalar_multi.txt");

        let mut registers = [0u64; 8];
        let mut programs = 0usize;
        let mut instructions = 0usize;
        let mut expected_size = 0usize;
        let mut current_count = 0usize;
        let mut initialized = false;

        for line in data.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();

            match parts.first().copied() {
                Some("PROGRAM") => {
                    assert_eq!(parts.len(), 3);
                    assert!(!initialized);
                    assert_eq!(parts[1].parse::<usize>().unwrap(), programs);

                    expected_size = parts[2].parse().unwrap();
                    current_count = 0;
                    programs += 1;
                }

                Some("INITIAL") => {
                    assert!(!initialized);
                    registers = parse_registers(&parts);
                    initialized = true;
                }

                Some("INS") => {
                    assert!(initialized);
                    assert_eq!(parts.len(), 6);

                    let raw = RawInstruction {
                        opcode: parts[1].parse().unwrap(),
                        dst: parts[2].parse().unwrap(),
                        src: parts[3].parse().unwrap(),
                        modifier: parts[4].parse().unwrap(),
                        immediate: parts[5].parse().unwrap(),
                    };

                    let reciprocal = if raw.opcode == 13 {
                        Some(randomx_reciprocal(raw.immediate))
                    } else {
                        None
                    };

                    execute_instruction(&mut registers, raw.to_instruction().unwrap(), reciprocal);

                    instructions += 1;
                    current_count += 1;
                }

                Some("RESULT") => {
                    assert!(initialized);
                    assert_eq!(current_count, expected_size);
                    assert_eq!(
                        registers,
                        parse_registers(&parts),
                        "Diferencia en programa {}",
                        programs - 1
                    );
                    initialized = false;
                }

                other => panic!("Registro desconocido: {other:?}"),
            }
        }

        assert!(!initialized);
        assert_eq!(programs, 10);
        assert!(instructions > 1000);

        println!(
            "Validados {} programas y {} instrucciones",
            programs, instructions
        );
    }
}
