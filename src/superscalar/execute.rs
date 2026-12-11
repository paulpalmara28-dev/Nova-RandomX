#[derive(Clone, Copy, Debug)]
pub enum Operation {
    Sub,
    Xor,
    AddShift,
    Mul,
    RotateRight,
    AddImmediate,
    XorImmediate,
    MulHigh,
    SignedMulHigh,
    MulReciprocal,
}

#[derive(Clone, Copy, Debug)]
pub struct Instruction {
    pub operation: Operation,
    pub dst: usize,
    pub src: usize,
    pub immediate: u32,
    pub shift: u32,
}

pub fn execute_instruction(
    registers: &mut [u64; 8],
    instruction: Instruction,
    reciprocal: Option<u64>,
) {
    assert!(instruction.dst < 8);
    assert!(instruction.src < 8);

    let dst = instruction.dst;
    let src = instruction.src;

    let a = registers[dst];
    let b = registers[src];

    registers[dst] = match instruction.operation {
        Operation::Sub => a.wrapping_sub(b),

        Operation::Xor => a ^ b,

        Operation::AddShift => {
            assert!(instruction.shift < 64);
            a.wrapping_add(b.wrapping_shl(instruction.shift))
        }

        Operation::Mul => a.wrapping_mul(b),

        Operation::RotateRight => a.rotate_right(instruction.immediate),

        Operation::AddImmediate => {
            let imm = instruction.immediate as i32 as i64 as u64;
            a.wrapping_add(imm)
        }

        Operation::XorImmediate => {
            let imm = instruction.immediate as i32 as i64 as u64;
            a ^ imm
        }

        Operation::MulHigh => ((a as u128 * b as u128) >> 64) as u64,

        Operation::SignedMulHigh => (((a as i64 as i128) * (b as i64 as i128)) >> 64) as i64 as u64,

        Operation::MulReciprocal => a.wrapping_mul(reciprocal.expect("Falta el recíproco")),
    };
}

pub fn execute_program(
    registers: &mut [u64; 8],
    instructions: &[Instruction],
    reciprocals: &[Option<u64>],
) {
    assert_eq!(instructions.len(), reciprocals.len());

    for (instruction, reciprocal) in instructions.iter().zip(reciprocals.iter()) {
        execute_instruction(registers, *instruction, *reciprocal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instr(operation: Operation) -> Instruction {
        Instruction {
            operation,
            dst: 0,
            src: 1,
            immediate: 0,
            shift: 0,
        }
    }

    #[test]
    fn wrapping_arithmetic() {
        let mut r = [0u64; 8];
        r[0] = 0;
        r[1] = 1;

        execute_instruction(&mut r, instr(Operation::Sub), None);
        assert_eq!(r[0], u64::MAX);

        execute_instruction(&mut r, instr(Operation::Mul), None);
        assert_eq!(r[0], u64::MAX);
    }

    #[test]
    fn unsigned_high_multiplication() {
        let mut r = [0u64; 8];
        r[0] = u64::MAX;
        r[1] = u64::MAX;

        execute_instruction(&mut r, instr(Operation::MulHigh), None);
        assert_eq!(r[0], u64::MAX - 1);
    }

    #[test]
    fn signed_high_multiplication() {
        let mut r = [0u64; 8];
        r[0] = (-2i64) as u64;
        r[1] = 3;

        execute_instruction(&mut r, instr(Operation::SignedMulHigh), None);
        assert_eq!(r[0], u64::MAX);
    }

    #[test]
    fn sign_extended_immediate() {
        let mut r = [0u64; 8];
        r[0] = 10;

        let mut instruction = instr(Operation::AddImmediate);
        instruction.immediate = 0xffff_fffe;

        execute_instruction(&mut r, instruction, None);
        assert_eq!(r[0], 8);
    }

    #[test]
    fn rotation_and_shift() {
        let mut r = [0u64; 8];
        r[0] = 1;
        r[1] = 3;

        let mut instruction = instr(Operation::AddShift);
        instruction.shift = 2;

        execute_instruction(&mut r, instruction, None);
        assert_eq!(r[0], 13);

        instruction.operation = Operation::RotateRight;
        instruction.immediate = 1;

        execute_instruction(&mut r, instruction, None);
        assert_eq!(r[0], 0x8000000000000006);
    }

    #[test]
    fn reciprocal_multiplication() {
        let mut r = [0u64; 8];
        r[0] = 7;

        execute_instruction(&mut r, instr(Operation::MulReciprocal), Some(11));

        assert_eq!(r[0], 77);
    }
}
