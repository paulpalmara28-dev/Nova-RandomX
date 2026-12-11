use super::control::{CompiledBranch, compile_cbranch};
use super::instruction::VmInstruction;
use super::opcodes::{VmOpcode, decode_opcode};

#[derive(Clone, Copy, Debug)]
pub struct CompiledInstruction {
    pub instruction: VmInstruction,
    pub decoded_opcode: VmOpcode,
    pub branch: Option<CompiledBranch>,
    pub reciprocal: Option<u64>,
}

pub fn compile_program(instructions: &[VmInstruction]) -> Result<Vec<CompiledInstruction>, String> {
    let mut usage = [-1i32; 8];
    let mut compiled = Vec::with_capacity(instructions.len());

    for (index, &instruction) in instructions.iter().enumerate() {
        let operation = decode_opcode(instruction.opcode);
        let dst = instruction.dst as usize % 8;
        let src = instruction.src as usize % 8;

        let branch = if operation == VmOpcode::Cbranch {
            Some(compile_cbranch(instruction, index as i32, &mut usage)?)
        } else {
            None
        };

        if branch.is_none() {
            match operation {
                VmOpcode::IaddRs
                | VmOpcode::IaddM
                | VmOpcode::IsubR
                | VmOpcode::IsubM
                | VmOpcode::ImulR
                | VmOpcode::ImulM
                | VmOpcode::ImulhR
                | VmOpcode::ImulhM
                | VmOpcode::IsmulhR
                | VmOpcode::IsmulhM
                | VmOpcode::InegR
                | VmOpcode::IxorR
                | VmOpcode::IxorM
                | VmOpcode::IrorR
                | VmOpcode::IrolR => {
                    usage[dst] = index as i32;
                }

                VmOpcode::ImulRcp => {
                    let divisor = instruction.immediate;

                    if divisor != 0 && !divisor.is_power_of_two() {
                        usage[dst] = index as i32;
                    }
                }

                VmOpcode::IswapR if dst != src => {
                    usage[dst] = index as i32;
                    usage[src] = index as i32;
                }

                _ => {}
            }
        }

        let reciprocal = if operation == VmOpcode::ImulRcp
            && instruction.immediate != 0
            && !instruction.immediate.is_power_of_two()
        {
            Some(crate::superscalar::reciprocal::randomx_reciprocal(
                instruction.immediate,
            ))
        } else {
            None
        };

        compiled.push(CompiledInstruction {
            instruction,
            decoded_opcode: operation,
            branch,
            reciprocal,
        });
    }

    Ok(compiled)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ins(opcode: u8, dst: u8, src: u8, immediate: u32) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier: 0,
            immediate,
        }
    }

    #[test]
    fn branch_targets_last_integer_writer() {
        let instructions = [ins(0, 2, 1, 0), ins(23, 3, 1, 0), ins(214, 2, 0, 0)];

        let compiled = compile_program(&instructions).unwrap();

        assert_eq!(compiled[2].branch.unwrap().target, 0);
    }

    #[test]
    fn branch_targets_minus_one_when_unused() {
        let compiled = compile_program(&[ins(214, 7, 0, 0)]).unwrap();

        assert_eq!(compiled[0].branch.unwrap().target, -1);
    }

    #[test]
    fn swap_updates_both_registers() {
        let compiled = compile_program(&[ins(116, 2, 5, 0), ins(214, 5, 0, 0)]).unwrap();

        assert_eq!(compiled[1].branch.unwrap().target, 0);
    }

    #[test]
    fn branch_resets_register_history() {
        let compiled =
            compile_program(&[ins(0, 2, 1, 0), ins(214, 2, 0, 0), ins(214, 2, 0, 0)]).unwrap();

        assert_eq!(compiled[1].branch.unwrap().target, 0);
        assert_eq!(compiled[2].branch.unwrap().target, 1);
    }

    #[test]
    fn invalid_reciprocal_does_not_update_history() {
        let compiled =
            compile_program(&[ins(214, 3, 0, 0), ins(76, 3, 0, 0), ins(214, 3, 0, 0)]).unwrap();

        assert_eq!(compiled[2].branch.unwrap().target, 0);
    }
}
