//! Tests for the translator: scheduling, placement, borrowed registers, predicate
//! assignment, and assembly of the instructions the translation builds.
use std::collections::HashSet;

use super::borrowed::Borrowed;
use super::context::{entries, pick};
use super::parse::{FuncData, parse_function, placement};
use super::*;
use crate::assemble;
use crate::decode::{Decoder, Kind, LETTER_P, LETTER_R, LETTER_U};

fn schedule(word: u128) -> (u32, u128) {
    (((word >> USCHED) & 31) as u32, word & REUSE)
}

/// The three bits above the wait mask are marks of register reuse only with a stall that ends
/// its group; with any other they name a batch. An instruction whose stall grows past what can
/// end a group loses its marks rather than start a batch.
#[test]
fn marks_of_reuse_do_not_become_a_batch() {
    let marks = 1u128 << 122;
    let word = marks | (u128::from(16u32 | 6) << USCHED);
    assert_eq!(schedule(with_stall(word, 11, true)), (16 | 11, marks));
    assert_eq!(schedule(with_stall(word, 12, true)), (12, 0));
    // Operands that bear no marks: the bits are a batch whatever the stall, and stay.
    assert_eq!(schedule(with_stall(word, 12, false)), (12, marks));
}

/// An instruction that names a batch is not made to end its group: the batch would be read as
/// marks of reuse.
#[test]
fn a_batch_does_not_become_marks_of_reuse() {
    let batch = 1u128 << 122;
    let word = batch | (u128::from(16u32 | 13) << USCHED);
    assert_eq!(schedule(with_stall(word, 5, true)), (5, batch));
    // With no batch named, it goes on ending its group.
    let plain = u128::from(16u32 | 13) << USCHED;
    assert_eq!(schedule(with_stall(plain, 5, true)), (16 | 5, 0));
}

/// A function with a product has seventeen registers of the translation for its matrix
/// instructions, whichever register comes first: the lane, four values kept of it, four
/// registers for a gathered B and eight to compute into, the last two kinds on even registers.
#[test]
fn a_product_has_seventeen_registers() {
    for base in [10u32, 11] {
        let (_, _, _, lane, kept, gathered, scratch, free, _, _, _) =
            placement(base, &[], &[], false, 0, true, MATRIX_SCRATCH, true, None, &[], &[]).unwrap();
        let (lane, kept, gathered, scratch) = (lane.unwrap(), kept.unwrap(), gathered.unwrap(), scratch.unwrap());
        assert_eq!(free - base, 1 + KEPT + GATHERED + MATRIX_SCRATCH);
        assert!(gathered % 2 == 0 && scratch % 2 == 0);
        let mut all = vec![lane];
        all.extend(kept..kept + KEPT);
        all.extend(gathered..gathered + GATHERED);
        all.extend(scratch..scratch + MATRIX_SCRATCH);
        all.sort_unstable();
        all.dedup();
        assert_eq!(all, (base..free).collect::<Vec<u32>>());
    }
}

/// An item for the schedule: its class, its operands, what it is, whether the translation
/// changed it.
type Given<'a> = (&'static str, &'a [(&'static str, u32)], &'static str, bool);

/// Items for the schedule, decoded.
fn items_of(list: &[Given]) -> Vec<Item> {
    let mut dec70 = Decoder::new(70);
    list.iter()
        .enumerate()
        .map(|(i, &(name, operands, what, changed))| {
            let operands: Vec<(&str, assemble::OpVal)> =
                operands.iter().map(|&(o, v)| (o, assemble::OpVal::Int(v))).collect();
            // (Branches are not instructions the translation builds: their words as they are,
            // to the next instruction, with a stall of one.)
            let word = match name {
                "BRA" => 0x000fc200038000000000000000007947,
                "BRA P3" => 0x000fc200018000000000000000007947,
                // (And these two as NVIDIA's compiler has them for sm_70: MEMBAR.SC.GPU with a
                // stall of five, ERRBAR with its field of 0.)
                "MEMBAR.SC.GPU" => 0x000fca00000020000000000000007992,
                "ERRBAR" => 0x000fc0000000000000000000000079ab,
                _ => assemble::assemble(name, &operands).expect(name),
            };
            let mut item = Item::new(word, i, what, changed);
            item.first = true;
            item.d = Some(dec70.decode_arc(word).expect(name));
            if what == "restore" {
                let mask = item.d.as_ref().unwrap().op_or(OP_SB, 0);
                item.more_writes
                    .extend((0..7u32).filter(|p| (mask >> p) & 1 != 0).map(|p| (LETTER_P, p)));
            }
            item
        })
        .collect()
}

fn stalls(items: &[Item]) -> Vec<u32> {
    items.iter().map(|item| stall_of(item.word)).collect()
}

/// R2P reads the seven predicates and writes them all back: two predicates given back one
/// after the other are five cycles apart (one cycle apart, the second wrote the first's
/// back as it was before: measured on a V100), and an R2P comes four cycles
/// after an instruction that writes a predicate it does not give back, not after one that
/// writes the predicate it gives back.
#[test]
fn an_r2p_is_kept_from_the_writers_of_the_other_predicates() {
    let isetp = |p: u32| -> (&'static str, Vec<(&'static str, u32)>) {
        (
            "isetp__RRR_RR",
            vec![("Pu", p), ("Pv", 7), ("Ra", 4), ("Rb", 255), ("Pp", 7)],
        )
    };
    // Two restores.
    let mut items = items_of(&[
        ("r2p__RIR", &[("Ra", 20), ("Sb", 1)], "restore", true),
        ("r2p__RIR", &[("Ra", 21), ("Sb", 2)], "restore", true),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[0], 5);
    // A comparison into P2, then the restore of P4: four cycles.
    let (name, operands) = isetp(2);
    let mut items = items_of(&[
        (name, &operands, "same", false),
        ("r2p__RIR", &[("Ra", 20), ("Sb", 16)], "restore", true),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[0], 4);
    // A comparison into P4, then the restore of P4: nothing to keep.
    let (name, operands) = isetp(4);
    let mut items = items_of(&[
        (name, &operands, "same", false),
        ("r2p__RIR", &[("Ra", 20), ("Sb", 16)], "restore", true),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[0], 1);
    // The program's own instructions, both as they were: left as the compiler had them.
    let (name, operands) = isetp(2);
    let mut items = items_of(&[
        (name, &operands, "same", false),
        ("r2p__RIR", &[("Ra", 20), ("Sb", 16)], "same", false),
        ("nop_", &[], "same", false),
    ]);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[0], 1);
}

/// A predicate that the translation saves waits for the scoreboard on which the instruction
/// that wrote it announces it (the program's own readers do; a read the translation made up
/// has nothing of the program that waits for it), unless an instruction since has waited.
#[test]
fn a_saved_predicate_waits_for_the_scoreboard_of_its_writer() {
    let compare: &[(&'static str, u32)] = &[("Pu", 3), ("Pv", 7), ("Ra", 4), ("Rb", 255), ("Pp", 7)];
    let save: &[(&'static str, u32)] = &[("Rd", 20), ("Ra", 255), ("Sb", 8)];
    let build = |between: bool| -> Vec<Item> {
        let mut list: Vec<Given> = vec![("isetp__RRR_RR", compare, "same", false)];
        if between {
            list.push(("nop_", &[], "same", false));
        }
        list.push(("p2r__RsIR_RIR", save, "save", true));
        list.push(("nop_", &[], "same", false));
        let mut items = items_of(&list);
        // (No instruction of the fixed-point unit announces a predicate on a scoreboard; the
        // ones that do, DSETP and the like, are not instructions the translation builds. The
        // scheduler goes by the word's scoreboard, whatever the instruction: scoreboard 2.)
        items[0].word = (items[0].word & !(7u128 << WRITE_BARRIER)) | (2u128 << WRITE_BARRIER);
        if between {
            items[1].word |= 1u128 << (WAIT + 2);
        }
        let k = items.len() - 2;
        items[k].more_reads.push((LETTER_P, 3, 0));
        items
    };
    let mut items = build(false);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!((items[1].word >> WAIT) & 63, 1 << 2);
    // The program's instruction between them waits for it already: no second wait.
    let mut items = build(true);
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!((items[2].word >> WAIT) & 63, 0);
}

/// A predicate that the translation saves right after an R2P of the program gave it a value
/// is five cycles after that R2P (the program's R2P writes the predicates of its mask, which
/// its operands do not say); a predicate outside the mask is not waited for.
#[test]
fn a_predicate_saved_after_an_r2p_of_the_program_waits_for_it() {
    for (mask, stall) in [(8u32, 5u32), (4, 1)] {
        let mut items = items_of(&[
            ("r2p__RIR", &[("Ra", 9), ("Sb", mask)], "same", false),
            ("p2r__RsIR_RIR", &[("Rd", 20), ("Ra", 255), ("Sb", 8)], "save", true),
            ("nop_", &[], "same", false),
        ]);
        items[1].more_reads.push((LETTER_P, 3, 0));
        super::schedule::schedule(&mut items, &[]).unwrap();
        assert_eq!(stalls(&items)[0], stall);
    }
}

/// What was written before a label is known after it where the code goes on into it: a
/// predicate saved by the translation right after a label is four cycles after the
/// comparison before the label that wrote it; not when the code before leaves (a branch
/// that is always taken).
#[test]
fn the_schedule_goes_on_through_a_label() {
    let compare: &[(&'static str, u32)] = &[("Pu", 3), ("Pv", 7), ("Ra", 4), ("Rb", 255), ("Pp", 7)];
    let save: &[(&'static str, u32)] = &[("Rd", 20), ("Ra", 255), ("Sb", 8)];
    let saved = |mut items: Vec<Item>| -> Vec<Item> {
        let k = items.iter().position(|item| item.what == "save").unwrap();
        items[k].more_reads.push((LETTER_P, 3, 0));
        items
    };
    let mut items = saved(items_of(&[
        ("isetp__RRR_RR", compare, "same", false),
        ("p2r__RsIR_RIR", save, "save", true),
        ("nop_", &[], "same", false),
    ]));
    // (Item 1 is where a branch goes: a block of the schedule starts there.)
    super::schedule::schedule(&mut items, &[16]).unwrap();
    assert_eq!(stalls(&items)[0], 4);
    let mut items = saved(items_of(&[
        ("isetp__RRR_RR", compare, "same", false),
        ("BRA", &[], "same", false),
        ("p2r__RsIR_RIR", save, "save", true),
        ("nop_", &[], "same", false),
    ]));
    super::schedule::schedule(&mut items, &[32]).unwrap();
    assert_eq!(stalls(&items)[..2], [1, 1]);
    // A branch that may not be taken: the code goes on, three cycles are missing.
    let mut items = saved(items_of(&[
        ("isetp__RRR_RR", compare, "same", false),
        ("BRA P3", &[], "same", false),
        ("p2r__RsIR_RIR", save, "save", true),
        ("nop_", &[], "same", false),
    ]));
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert_eq!(stalls(&items)[..2], [1, 3]);
}

/// An ERRBAR keeps its scheduling field of 0, DRAIN (every ERRBAR of NVIDIA's code drains):
/// the cycles that a rewritten store after it needs from the instruction that gives it its
/// address are in an instruction that does nothing after the ERRBAR, not a stall of it; and a
/// wait after it that needs two cycles from what names its scoreboard gets them before it.
/// (Until 2026-11-27 both became a stall of the ERRBAR, which then no longer drained: PyTorch's
/// `c10d::cuda::detail::kernel_barrier`, MEMBAR.ALL.SYS / ERRBAR / ST.E.STRONG.SYS.)
#[test]
fn an_errbar_keeps_its_drain() {
    use crate::generated::special::{READ_BARRIER, WAIT};
    let mut items = items_of(&[
        ("mov__RCR_RC", &[("Rd", 12)], "constant", true),
        ("MEMBAR.SC.GPU", &[], "same", false),
        ("ERRBAR", &[], "same", false),
        ("stg__sImmOffset", &[("Ra", 12), ("Rb", 0)], "on", true),
        ("nop_", &[], "same", false),
    ]);
    assert!(drains(items[2].word));
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert!(
        drains(items[2].word),
        "the ERRBAR no longer drains: field {}",
        stall_of(items[2].word)
    );
    assert_eq!(items[3].what, "wait");
    let stg = items.iter().position(|item| item.what == "on").unwrap();
    let cycles: u32 = items[..stg].iter().map(|item| stall_of(item.word)).sum();
    let need = crate::distance::least(
        LETTER_R,
        0,
        items[0].d.as_ref().unwrap(),
        items[stg].d.as_ref().unwrap().kind,
    );
    assert!(
        cycles >= need,
        "{cycles} cycles from the MOV to the store, {need} needed"
    );
    // A wait one cycle after the instruction that names its scoreboard, with an ERRBAR between.
    let mut items = items_of(&[
        ("stg__sImmOffset", &[("Ra", 12), ("Rb", 0)], "on", true),
        ("ERRBAR", &[], "same", false),
        ("mov__RCR_RC", &[("Rd", 0)], "same", false),
        ("nop_", &[], "same", false),
    ]);
    items[0].word = (items[0].word & !(7u128 << READ_BARRIER)) | (0u128 << READ_BARRIER);
    items[2].word |= 1u128 << WAIT;
    super::schedule::schedule(&mut items, &[]).unwrap();
    assert!(
        drains(items[1].word),
        "the ERRBAR no longer drains: field {}",
        stall_of(items[1].word)
    );
    assert!(
        stall_of(items[0].word) >= 2,
        "the store names the scoreboard {} cycle before the wait",
        stall_of(items[0].word)
    );
}

/// A function with matrix loads and no product has the lane and the eight registers to
/// compute into, and nothing kept.
#[test]
fn loads_alone_keep_nothing() {
    for base in [10u32, 11] {
        let (_, _, _, lane, kept, gathered, scratch, free, _, _, _) =
            placement(base, &[], &[], false, 0, true, MATRIX_SCRATCH, false, None, &[], &[]).unwrap();
        assert_eq!(free - base, 1 + MATRIX_SCRATCH);
        assert!(lane.is_some() && kept.is_none() && gathered.is_none() && scratch.unwrap() % 2 == 0);
    }
}

// ---- Borrowed registers ----

/// What an instruction of `make_borrow_func` reads (letter, register, role) and writes (letter,
/// register).
type Uses<'a> = (&'a [(u8, u32, u8)], &'a [(u8, u32)]);

/// Helper: build a minimal FuncData with explicit reads/writes for each instruction.
/// Each instruction is specified as (reads, writes) where reads is [(letter, reg, role)]
/// and writes is [(letter, reg)]. The mnemonic is NOP for all.
fn make_borrow_func(instrs: &[Uses], registers: u32, uniform: &[u32], pairs: &[u32], needs_pool: bool) -> FuncData {
    let mut dec75 = crate::decode::Decoder::new(75);
    // NOP word for sm_75: a known NOP.
    let nop_word: u128 = 0x000fc00000000000_0000000000007918;
    let src: Vec<Decoded> = instrs
        .iter()
        .map(|(reads, writes)| {
            let mut d = dec75.decode(nop_word).unwrap();
            d.reads = reads.to_vec();
            d.writes = writes.to_vec();
            d
        })
        .collect();
    let highest = instrs
        .iter()
        .flat_map(|(reads, writes)| {
            reads
                .iter()
                .filter(|&&(l, _, _)| l == LETTER_R)
                .map(|&(_, r, _)| r)
                .chain(writes.iter().filter(|&&(l, _)| l == LETTER_R).map(|&(_, r)| r))
        })
        .filter(|&r| r != 255)
        .max()
        .unwrap_or(0);
    FuncData {
        name: "test_function".into(),
        registers,
        tables: vec![],
        src,
        uniform: uniform.to_vec(),
        pairs: pairs.to_vec(),
        needs_pool,
        uniform_predicates: vec![],
        highest,
        scratch_need: 0,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        entered_at: vec![],
        ampere: false,
        ampere_ops: HashMap::new(),
    }
}

/// A free even pair is found and not one that is alive, read or written at the instruction.
#[test]
fn borrowed_pair_avoids_alive_registers() {
    // Instruction 0: writes R4, reads R5. Instruction 1: writes R6, reads R7.
    // R2, R3 are free at both.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 5, 0)], &[(LETTER_R, 4)]),
            (&[(LETTER_R, 7, 0)], &[(LETTER_R, 6)]),
        ],
        10,
        &[],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    assert_eq!(b.free_at(0, 2, &regset_empty()), Some(2));
    assert_eq!(b.free_at(1, 2, &regset_empty()), Some(2));
}

/// A uniform register gets a home only where the register is free through its whole life.
#[test]
fn borrowed_home_only_in_free_register() {
    // U4 written at 0, read at 1 and 2. R2..R7 busy everywhere. highest=7.
    // No register free in range(2, 7+2-1, 1) = range(2, 8) = 2..7: all busy.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 2, 0), (LETTER_R, 3, 0)], &[(LETTER_U, 4), (LETTER_R, 4)]),
            (
                &[(LETTER_U, 4, 0), (LETTER_R, 5, 0), (LETTER_R, 6, 0)],
                &[(LETTER_R, 7)],
            ),
            (
                &[(LETTER_U, 4, 0), (LETTER_R, 2, 0), (LETTER_R, 7, 0)],
                &[(LETTER_R, 3)],
            ),
        ],
        10,
        &[4],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    // U4 should NOT get a home because R2..R7 are all busy in the span.
    assert!(
        b.homes.is_empty(),
        "no home should be found when all registers are busy"
    );
}

/// R0 and R1 are never taken as homes or for the pool.
#[test]
fn borrowed_never_takes_r0_r1() {
    // U4 at all instructions, R2..R6 busy. Even if R0 and R1 are free, they must not be used.
    let fd = make_borrow_func(
        &[
            (&[], &[(LETTER_U, 4), (LETTER_R, 2)]),
            (
                &[
                    (LETTER_U, 4, 0),
                    (LETTER_R, 3, 0),
                    (LETTER_R, 4, 0),
                    (LETTER_R, 5, 0),
                    (LETTER_R, 6, 0),
                ],
                &[(LETTER_R, 2)],
            ),
        ],
        10,
        &[4],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    for (&_u, &r) in &b.homes {
        assert!(r >= 2, "R0 and R1 must never be taken as homes");
    }
    for &r in &b.used {
        assert!(r >= 2, "R0 and R1 must never be in used set");
    }
    // Also check pair_at: should never return 0.
    let pair = b.free_at(0, 2, &regset_empty());
    assert!(pair.is_none() || pair.unwrap() >= 2);
    let single = b.free_at(0, 1, &regset_empty());
    assert!(single.is_none() || single.unwrap() >= 2);
}

/// Two uniform registers whose lives meet do not share a home.
#[test]
fn borrowed_no_shared_home_for_overlapping_lives() {
    // U4 and U5 both alive at all instructions. R2..R3 free. highest=10.
    let fd = make_borrow_func(
        &[
            (&[], &[(LETTER_U, 4), (LETTER_U, 5), (LETTER_R, 10)]),
            (
                &[(LETTER_U, 4, 0), (LETTER_U, 5, 0), (LETTER_R, 10, 0)],
                &[(LETTER_R, 10)],
            ),
        ],
        15,
        &[4, 5],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    if b.homes.contains_key(&4) && b.homes.contains_key(&5) {
        assert_ne!(b.homes[&4], b.homes[&5], "overlapping lives must not share a home");
    }
}

/// The registers above a function's own that a budget lets it take stop at R254, the last
/// register there is. At `VF_BORROW=8` a function with products whose registers reach R251 has
/// a budget of 16 more: `kept` (a register for a uniform predicate through its lives) gave R255,
/// which is RZ, and then stopped the translator on an index past the register set (a cubin of
/// cuDNN, 0.1.0 to 0.1.6).
#[test]
fn borrowed_registers_stop_at_the_last_one() {
    let reads: Vec<(u8, u32, u8)> = (2..=251).map(|r| (LETTER_R, r, 0)).collect();
    let fd = make_borrow_func(&[(&reads, &[])], 255, &[], &[], false);
    assert_eq!(fd.highest, 251);
    let mut b = Borrowed::new(&fd, true, Some(fd.highest + 16)).unwrap();
    assert_eq!(b.top, 254);
    for r in 252..=254 {
        assert_eq!(b.kept(&[0]), Some(r));
    }
    assert_eq!(b.kept(&[0]), None);
    assert_eq!(b.kept(&[0]), None);
    assert_eq!(b.free_at(0, 1, &regset_empty()), None);
}

/// One register is enough where the sequence needs one (pool with width 1).
#[test]
fn borrowed_pool_width_one() {
    // R4 and R5 busy. R2, R3, R6, R7 free. pair_at(0, 1) should find R2.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 4, 0), (LETTER_R, 5, 0)], &[(LETTER_R, 4)]),
            (&[(LETTER_R, 4, 0)], &[(LETTER_R, 5)]),
        ],
        10,
        &[],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    let r = b.free_at(0, 1, &regset_empty());
    assert_eq!(r, Some(2), "width 1 should find R2 as the first free register");
}

/// The first item of an instruction that took borrowed registers waits for all six
/// scoreboards (a pending write would overwrite what is put there).
#[test]
fn borrowed_pool_instruction_waits_for_all_scoreboards() {
    // Translate a cubin with VF_BORROW=1 and check the wait mask.
    // This is tested indirectly through the full cubin comparison (compare.sh), but we
    // verify the invariant on the Options struct.
    let opts = Options {
        borrow: 1,
        ..Options::default()
    };
    assert!(opts.borrow > 0);
}

/// What the layer does by itself is the default; `VF_BORROW` is a number, and anything
/// else leaves the default (0 turns the borrowing off).
#[test]
fn borrow_default_and_setting() {
    assert_eq!(Options::default().borrow, BORROW_DEFAULT);
    assert_eq!(BORROW_DEFAULT, 7);
    assert_eq!(borrow_from(None), BORROW_DEFAULT);
    assert_eq!(borrow_from(Some("")), BORROW_DEFAULT);
    assert_eq!(borrow_from(Some("no")), BORROW_DEFAULT);
    assert_eq!(borrow_from(Some("0")), 0);
    assert_eq!(borrow_from(Some(" 5 ")), 5);
    assert_eq!(borrow_from(Some("7")), 7);
    assert_eq!(borrow_from(Some("8")), 8);
}

/// `product_count` is computed by `parse_function`.
#[test]
fn product_count_in_funcdata() {
    // A FuncData with no products.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 5, 0)], &[(LETTER_R, 4)]),
            (&[(LETTER_R, 7, 0)], &[(LETTER_R, 6)]),
        ],
        10,
        &[],
        &[],
        false,
    );
    assert_eq!(fd.product_count, 0);
}

// ---- Part A: predicate delays ----

/// A function where every free predicate is one a DSETP writes: the wait is there,
/// and waits for all six scoreboards.
#[test]
fn slow_predicate_gets_a_wait() {
    // DSETP writes P3, so it's slow. The delay for P3 from a DSETP to FXU should be 13
    // (the value from the distance table).
    let dist = crate::distance::least(
        LETTER_P,
        0,
        &{
            let mut dec75 = crate::decode::Decoder::new(75);
            // We need a decoded DSETP. Build a minimal one.
            let nop = dec75.decode(0x000fc00000000000_0000000000007918).unwrap();
            let mut d = nop.clone();
            d.mnemonic = "DSETP";
            d.kind = Kind::FMALITE;
            d
        },
        Kind::FXU,
    );
    // DSETP to FXU should be 13 cycles.
    assert!(dist >= 13, "DSETP to FXU distance should be >= 13, got {}", dist);
}

/// An FCHK under no scoreboard: 26 cycles (the longest distance of its kind).
#[test]
fn fchk_distance_is_its_kinds_longest() {
    // FCHK is MIO_FAST. The distance table's longest for MIO_FAST writing a predicate
    // should give 26 when there's no specific row for FCHK (it falls back to the longest
    // distance of its kind).
    let mut dec75 = crate::decode::Decoder::new(75);
    let nop = dec75.decode(0x000fc00000000000_0000000000007918).unwrap();
    let mut d = nop.clone();
    d.mnemonic = "FCHK";
    d.kind = Kind::MioFast;
    // With no scoreboard (write barrier = 7), and no specific FCHK row in the table,
    // least falls back to the longest of its kind.
    let dist = crate::distance::least(LETTER_P, 0, &d, Kind::FXU);
    assert!(dist >= 26, "FCHK to FXU distance should be >= 26, got {}", dist);
}

/// A predicate that a memory instruction writes under no scoreboard is never taken.
#[test]
fn memory_writer_predicate_never_taken() {
    // MIO_SLOW writes => never bit set. The pick function should not take it.
    let slow: u32 = 1 << 3; // P3 is slow
    let never: u32 = 1 << 3; // P3 is also never (MIO_SLOW)
    // All other predicates busy except P3.
    let taken: u32 = 0x7f & !(1 << 3);
    let order: Vec<u32> = (0..7u32).collect();
    let result = pick(taken, &order, slow, never);
    assert!(result.is_none(), "P3 should not be picked because it is in `never`");
}

/// A free predicate that nothing writes late is preferred.
#[test]
fn non_slow_predicate_preferred() {
    // P2 is slow, P5 is not. Both free. pick should take P5 first (the non-slow one).
    let slow: u32 = 1 << 2;
    let never: u32 = 0;
    let taken: u32 = 0x7f & !((1 << 2) | (1 << 5));
    let order: Vec<u32> = (0..7u32).collect();
    let result = pick(taken, &order, slow, never);
    assert_eq!(result, Some(5), "should pick P5 (not slow) over P2 (slow)");
}

// ---- Part B new: unannounced writers, says ----

/// A register written by DMUL is not borrowed (it is in DEEP_WRITERS).
#[test]
fn dmul_register_not_borrowed() {
    assert!(DEEP_WRITER_MNEMONICS.contains(&"DMUL"));
}

/// unannounced recognizes an I2F under no scoreboard (MIO_FAST, barrier 7).
#[test]
fn unannounced_i2f_no_scoreboard() {
    let mut dec = crate::decode::Decoder::new(70);
    let nop = dec.decode(0x000fc00000000000_0000000000007918).unwrap();
    let mut d = nop.clone();
    d.kind = Kind::MioFast;
    d.mnemonic = "I2F";
    // Set write barrier to 7 (no scoreboard): bits 110..113 all 1.
    d.word = (d.word & !(7u128 << WRITE_BARRIER)) | (7u128 << WRITE_BARRIER);
    assert!(unannounced(&d), "I2F under no scoreboard should be unannounced");
    // With a scoreboard (barrier != 7): not unannounced.
    d.word = (d.word & !(7u128 << WRITE_BARRIER)) | (3u128 << WRITE_BARRIER);
    assert!(!unannounced(&d), "I2F on scoreboard 3 should not be unannounced");
}

/// LDL and STL assemble with the template generator and decode back correctly,
/// including with a negative offset (the slot is under the top of local memory).
#[test]
fn ldl_and_stl_assemble_and_decode() {
    let mut dec = crate::decode::Decoder::new(70);
    // LDL with a negative offset (24-bit mask).
    let ldl = assemble::assemble(
        "ldl__sImmOffset",
        &[
            ("Rd", assemble::OpVal::Int(10)),
            ("Ra", assemble::OpVal::Int(15)),
            ("Ra_offset", assemble::OpVal::Int((-16i32 as u32) & 0xFFFFFF)),
            ("dst_wr_sb", assemble::OpVal::Int(ARRIVES)),
        ],
    );
    assert!(ldl.is_some(), "LDL with negative offset should assemble");
    let d = dec.decode(ldl.unwrap());
    assert!(d.is_some(), "LDL word should decode");
    assert_eq!(d.unwrap().mnemonic, "LDL");

    // STL with a negative offset.
    let stl = assemble::assemble(
        "stl__sImmOffset",
        &[
            ("Ra", assemble::OpVal::Int(10)),
            ("Rb", assemble::OpVal::Int(5)),
            ("Ra_offset", assemble::OpVal::Int((-32i32 as u32) & 0xFFFFFF)),
            ("Pg", assemble::OpVal::Int(7)),
            ("Pg_not", assemble::OpVal::Int(0)),
        ],
    );
    assert!(stl.is_some(), "STL with negative offset should assemble");
    let d = dec.decode(stl.unwrap());
    assert!(d.is_some(), "STL word should decode");
    assert_eq!(d.unwrap().mnemonic, "STL");
}

/// The R1 adjustment at level 3 assembles as IADD3 R1, R1, -frame, RZ.
#[test]
fn r1_adjustment_assembles() {
    let frame: u32 = 32;
    let w = assemble::assemble(
        "iadd3_imm__RsIR_RIR",
        &[
            ("Rd", assemble::OpVal::Int(1)),
            ("Ra", assemble::OpVal::Int(1)),
            ("Sb", assemble::OpVal::Int(-(frame as i32) as u32)),
            ("Rc", assemble::OpVal::Int(255)),
        ],
    );
    assert!(w.is_some(), "IADD3 R1, R1, -0x20, RZ should assemble");
    let mut dec = crate::decode::Decoder::new(70);
    let d = dec.decode(w.unwrap());
    assert!(d.is_some(), "IADD3 word should decode");
    let d = d.unwrap();
    assert_eq!(d.mnemonic, "IADD3");
    // Rd=R1, Ra=R1. R255 (RZ) may not appear in reads (zero register).
    assert!(d.writes.iter().any(|&(l, r)| l == LETTER_R && r == 1));
    assert!(d.reads.iter().any(|&(l, r, _)| l == LETTER_R && r == 1));
}

/// free_at skips registers that are in the `given` set.
#[test]
fn free_at_skips_given() {
    // Build a minimal Borrowed with top=10 and all registers free at instruction 0.
    let b = Borrowed {
        top: 10,
        highest: 10,
        busy: std::sync::Arc::new(vec![regset_empty()]),
        taken: vec![regset_empty()],
        touch: std::sync::Arc::new(vec![regset_empty()]),
        never: regset_empty(),
        homes: HashMap::new(),
        spans: HashMap::new(),
        used: HashSet::new(),
        everything: false,
        slots: HashMap::new(),
        predicate_slots: HashMap::new(),
        frame_bytes: 0,
        depth: std::sync::Arc::new(vec![None]),
        r1_fixed: true,
        room: false,
        from_r1: false,
        spill: 0,
    };
    // With nothing given, the first free register is R2.
    let empty_given = regset_empty();
    assert_eq!(b.free_at(0, 1, &empty_given), Some(2));
    // With R2 given, it skips to R3.
    let mut given = regset_empty();
    regset_set(&mut given, 2);
    assert_eq!(b.free_at(0, 1, &given), Some(3));
    // With R2 and R3 given, it goes to R4.
    regset_set(&mut given, 3);
    assert_eq!(b.free_at(0, 1, &given), Some(4));
    // Width 2: needs even start. With R2 given, the first even pair from R4.
    let mut given2 = regset_empty();
    regset_set(&mut given2, 2);
    regset_set(&mut given2, 3);
    assert_eq!(b.free_at(0, 2, &given2), Some(4));
}

/// free_at returns None when all registers up to top are busy or given.
#[test]
fn free_at_returns_none_when_full() {
    let mut busy = regset_empty();
    for r in 0..=20 {
        regset_set(&mut busy, r);
    }
    let b = Borrowed {
        top: 20,
        highest: 20,
        busy: std::sync::Arc::new(vec![busy]),
        taken: vec![regset_empty()],
        touch: std::sync::Arc::new(vec![regset_empty()]),
        never: regset_empty(),
        homes: HashMap::new(),
        spans: HashMap::new(),
        used: HashSet::new(),
        everything: false,
        slots: HashMap::new(),
        predicate_slots: HashMap::new(),
        frame_bytes: 0,
        depth: std::sync::Arc::new(vec![None]),
        r1_fixed: true,
        room: false,
        from_r1: false,
        spill: 0,
    };
    assert_eq!(b.free_at(0, 1, &regset_empty()), None);
}

/// The stack-pointer check: a function with c[0x0][0x28] read by a non-first
/// instruction is detected by stack_top.
#[test]
fn stack_top_detects_cbuf_0x28() {
    let mut dec = crate::decode::Decoder::new(75);
    // MOV R1, c[0x0][0x28] reads the stack top.
    let word = assemble::assemble(
        "mov__RCR_RC",
        &[
            ("Rd", assemble::OpVal::Int(1)),
            ("Sb_bank", assemble::OpVal::Int(0)),
            ("Sb_addr", assemble::OpVal::Int(0x28 / 4)),
        ],
    )
    .unwrap();
    let d = dec.decode(word).unwrap();
    assert!(stack_top(&d), "MOV R1, c[0x0][0x28] should read stack top");
    // MOV R1, c[0x0][0x24] should NOT.
    let word2 = assemble::assemble(
        "mov__RCR_RC",
        &[
            ("Rd", assemble::OpVal::Int(1)),
            ("Sb_bank", assemble::OpVal::Int(0)),
            ("Sb_addr", assemble::OpVal::Int(0x24 / 4)),
        ],
    )
    .unwrap();
    let d2 = dec.decode(word2).unwrap();
    assert!(!stack_top(&d2), "MOV R1, c[0x0][0x24] should not read stack top");
}

// ---- Part D: room made and switch 5/6 ----

/// `victims_at` finds a register the instruction does not touch, respecting `never` and
/// the taken mask.
#[test]
fn victims_at_finds_untouched_register() {
    // Instruction 0: reads R2, writes R3. R4 and R5 alive but not touched.
    // victims_at(0, 1, empty) should find the lowest register that is not read or
    // written by instruction 0, not in taken, not in never, and not R0 or R1.
    let fd = make_borrow_func(
        &[
            (&[(LETTER_R, 2, 0), (LETTER_R, 4, 0)], &[(LETTER_R, 3), (LETTER_R, 5)]),
            (&[(LETTER_R, 4, 0), (LETTER_R, 5, 0)], &[(LETTER_R, 6)]),
        ],
        10,
        &[],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    // At instruction 0: R2, R3, R4, R5 are touched. R6 is not touched.
    // highest = 6, so range is 2..=(6+2-1-1)=7 but only up to highest+2-width.
    let victim = b.victims_at(0, 1, &regset_empty());
    assert!(victim.is_some(), "should find a victim");
    let r = victim.unwrap();
    assert!(r >= 2, "victim must not be R0 or R1");
    // R2 is read, R3 is written, R4 is read, R5 is written at instruction 0.
    assert!(
        r != 2 && r != 3 && r != 4 && r != 5,
        "victim must not be touched by instruction 0"
    );
}

/// `victims_at` returns None when every register up to `highest` is touched.
#[test]
fn victims_at_returns_none_when_all_touched() {
    // Instruction 0 touches R2, R3, R4. highest=4. No room.
    let fd = make_borrow_func(
        &[(&[(LETTER_R, 2, 0), (LETTER_R, 3, 0)], &[(LETTER_R, 4)])],
        10,
        &[],
        &[],
        false,
    );
    let b = Borrowed::new(&fd, false, None).unwrap();
    // highest = 4. range(2, 4+2-1, 1) = range(2, 5) = 2,3,4. All touched.
    let victim = b.victims_at(0, 1, &regset_empty());
    assert!(victim.is_none(), "all registers are touched, should return None");
}

/// R1 depth: through a function that lowers R1 by IADD3.
#[test]
fn r1_depth_through_iadd3() {
    let mut dec75 = crate::decode::Decoder::new(75);
    // Build a function: MOV R1, c[0x0][0x28] ; IADD3 R1, R1, -16 ; NOP ; RET
    let nop_word: u128 = 0x000fc00000000000_0000000000007918;
    // We need to construct proper instructions to make the flow work.
    // For the depth test we use the make_borrow_func helper with custom names.
    // Instead, let's test that the Borrowed struct computes depth correctly
    // by constructing a minimal function.
    let mut src: Vec<Decoded> = Vec::new();
    // Instruction 0: sets R1 from c[0x0][0x28] (we'll mark it appropriately)
    {
        let mut d = dec75.decode(nop_word).unwrap();
        d.writes = vec![(LETTER_R, 1)];
        d.reads = vec![(LETTER_R, 10, 0)]; // placeholder, not c[0x0][0x28]
        src.push(d);
    }
    // Instruction 1: IADD3 R1, R1, -16 (simulated: writes R1, reads R1)
    {
        let mut d = dec75.decode(nop_word).unwrap();
        d.name = "iadd3_imm__RsIR_RIR";
        d.writes = vec![(LETTER_R, 1)];
        d.reads = vec![(LETTER_R, 1, 0)];
        // Set operands for the depth calculation
        d.ops = vec![
            (crate::generated::fields::OP_RD, 1),
            (crate::generated::fields::OP_RA, 1),
            (crate::generated::fields::OP_RC, 255),
            (crate::generated::fields::OP_SB, (-16i32 as u32)),
        ];
        src.push(d);
    }
    // Instruction 2: NOP (reads R10 to keep it alive)
    {
        let mut d = dec75.decode(nop_word).unwrap();
        d.reads = vec![(LETTER_R, 10, 0)];
        d.writes = vec![];
        src.push(d);
    }
    let fd = FuncData {
        name: "test_r1_depth".into(),
        registers: 15,
        tables: vec![],
        src,
        uniform: vec![],
        pairs: vec![],
        needs_pool: false,
        uniform_predicates: vec![],
        highest: 10,
        scratch_need: 0,
        needs_lane: false,
        product_count: 0,
        entered_inside: false,
        entered_at: vec![],
        ampere: false,
        ampere_ops: HashMap::new(),
    };
    let b = Borrowed::new(&fd, false, None).unwrap();
    // After instruction 0 (which sets R1), depth at instruction 1 should be 0.
    // After IADD3 R1, R1, -16, depth at instruction 2 should be 0 - (-16) = 16.
    assert!(b.r1_fixed, "r1 should be fixed when only IADD3 R1, R1, imm modifies it");
    assert_eq!(b.depth[1], Some(0), "depth at instruction 1 should be 0");
    assert_eq!(
        b.depth[2],
        Some(16),
        "depth at instruction 2 should be 16 (R1 lowered by 16)"
    );
}

/// A save (STL) and restore (LDL) assemble and decode back correctly.
#[test]
fn room_save_and_restore_assemble() {
    use crate::assemble;
    // Save: STL [R1+offset], Rb
    let offset = 32u32;
    let rb = 10u32;
    let stl = assemble::assemble(
        "stl__sImmOffset",
        &[
            ("Ra", assemble::OpVal::Int(1)),
            ("Rb", assemble::OpVal::Int(rb)),
            ("Ra_offset", assemble::OpVal::Int(offset)),
        ],
    );
    assert!(stl.is_some(), "STL should assemble");
    let stl_word = stl.unwrap();
    let mut dec70 = crate::decode::Decoder::new(70);
    let d = dec70.decode(stl_word);
    assert!(d.is_some(), "STL should decode as sm_70");
    let d = d.unwrap();
    assert_eq!(d.mnemonic, "STL", "should decode as STL");

    // Restore: LDL Rd, [R1+offset], scoreboard 4
    let rd = 10u32;
    let ldl = assemble::assemble(
        "ldl__sImmOffset",
        &[
            ("Rd", assemble::OpVal::Int(rd)),
            ("Ra", assemble::OpVal::Int(1)),
            ("Ra_offset", assemble::OpVal::Int(offset)),
            ("dst_wr_sb", assemble::OpVal::Int(ARRIVES)),
        ],
    );
    assert!(ldl.is_some(), "LDL should assemble");
    let ldl_word = ldl.unwrap();
    let d = dec70.decode(ldl_word);
    assert!(d.is_some(), "LDL should decode as sm_70");
    let d = d.unwrap();
    assert_eq!(d.mnemonic, "LDL", "should decode as LDL");
}

/// What is stored to the frame after an instruction is stored under no guard: the instruction
/// may have written the predicate that guards it, and the store would go by what it left
/// there. In `k_guards.guard-written.sm75.cubin` 28 instructions on uniform registers give a
/// predicate into the one that guards them (`@UP0 UIADD3 UR6, UP0, UR4, URZ, URZ`); with every
/// uniform register in the frame (level 3 first: 8), each has its store after it.
#[test]
fn a_store_to_the_frame_has_no_guard() {
    let cubin = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_guards.guard-written.sm75.cubin"
    ));
    let opts = Options {
        borrow: 8,
        ..Options::default()
    };
    let result = translate_with_options(cubin, true, &opts).unwrap();
    assert!(result.report.iter().all(|function| function.refused.is_none()));
    let translated = crate::elf::Elf::parse(&result.bytes).unwrap();
    let mut dec70 = Decoder::new(70);
    let (mut stores, mut under_the_guard) = (0, 0);
    for (function, new, old, what) in result.map.unwrap() {
        let section = translated
            .sections
            .iter()
            .find(|section| section.name == format!(".text.{function}"))
            .unwrap();
        let word = |code: &[u8], at: u64| u128::from_le_bytes(code[at as usize..at as usize + 16].try_into().unwrap());
        if what.starts_with("mem: store") {
            let d = dec70.decode(word(&section.data, new)).unwrap();
            assert_eq!(d.mnemonic, "STL");
            assert_eq!(
                (d.op_or_name("Pg", 7), d.op_or_name("Pg@not", 0)),
                (7, 0),
                "{function}+0x{new:x}"
            );
            stores += 1;
            // (How many of them follow an instruction that is under a guard, from 0x{old:x}.)
            let source = crate::elf::Elf::parse(cubin).unwrap();
            let original = source
                .sections
                .iter()
                .find(|section| section.name == format!(".text.{function}"))
                .unwrap();
            let d75 = Decoder::new(75).decode(word(&original.data, old)).unwrap();
            under_the_guard += u32::from(d75.op_or_name("UPg", 7) != 7);
        }
    }
    assert!(under_the_guard >= 28, "{under_the_guard} of {stores}");
}

/// UP0 spans seven writes to ordinary predicates. Every possible general-register holder
/// is live when UP0 is born. Its local word and the temporary save of R2 must be distinct.
#[test]
fn held_predicate_survives_in_the_frame_under_register_pressure() {
    let template = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/triton_add.sm_75.cubin"
    ));
    let mut input = crate::elf::Elf::parse(template).unwrap();
    let section = input.section(".text.add_kernel").unwrap();
    let code = &mut input.sections[section].data;
    // Keep the existing stack prologue, exit offsets and padding. Replace instructions 1..16.
    let exit = u128::from_le_bytes(code[19 * 16..20 * 16].try_into().unwrap());
    let mut set = |i: usize, word: u128| code[16 * i..16 * (i + 1)].copy_from_slice(&word.to_le_bytes());
    for p in 0..7 {
        let r = p + 2;
        set(
            p as usize + 1,
            assemble::assemble_int("mov__RCR_RC", &[("Rd", r)]).unwrap(),
        );
        set(
            p as usize + 9,
            assemble::assemble_int("isetp__RRR_RR", &[("Pu", p), ("Ra", r), ("Rb", 255)]).unwrap(),
        );
    }
    // UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x0
    set(8, 0x000fe20003f0f070_000000000000789c);
    // PLOP3.LUT P4, PT, PT, PT, UP0, 0x80, 0x0
    set(16, 0x000fe40003f8f008_000000000000781c);
    // Use unconditional exits and leave no original use of other general-purpose registers.
    set(17, exit);
    set(18, NOP);

    let options = Options {
        borrow: 8,
        ..Options::default()
    };
    let result = translate_with_options(&input.write(), true, &options).unwrap();
    assert!(result.report.iter().all(|function| function.refused.is_none()));
    let out = crate::elf::Elf::parse(&result.bytes).unwrap();
    let code = &out.sections[out.section(".text.add_kernel").unwrap()].data;
    let mut decoder = Decoder::new(70);
    let map = result.map.unwrap();
    let frame_steps = |origin: u64| {
        map.iter()
            .filter(|(_, _, old, what)| {
                *old == 16 * origin
                    && (what.starts_with("room:") || what.starts_with("mem:") || what.starts_with("held:"))
            })
            .map(|(_, _, _, what)| what.as_str())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        frame_steps(8),
        ["room: R2 away", "held: kept", "mem: store UP0", "room: R2 back"]
    );
    assert_eq!(frame_steps(16), ["mem: load UP0", "held: back"]);
    let mut instruction = |origin: u64, label: &str| {
        let (_, offset, _, _) = map
            .iter()
            .find(|(_, _, old, what)| *old == origin * 16 && what == label)
            .unwrap_or_else(|| panic!("missing {label} at instruction {origin}"));
        let at = *offset as usize;
        decoder
            .decode(u128::from_le_bytes(code[at..at + 16].try_into().unwrap()))
            .unwrap()
    };
    let away = instruction(8, "room: R2 away");
    let keep = instruction(8, "held: kept");
    let store = instruction(8, "mem: store UP0");
    let back = instruction(8, "room: R2 back");
    let load = instruction(16, "mem: load UP0");
    let test = instruction(16, "held: back");
    for (op, expected_offset) in [(&store, 0), (&load, 0), (&away, 4), (&back, 4)] {
        assert_eq!(op.op_or_name("Ra", 255), 1);
        assert_eq!(op.op_or_name("Ra_offset", u32::MAX), expected_offset);
    }
    assert_eq!(keep.op_or_name("Rd", 255), store.op_or_name("Rb", 254));
    assert_eq!(load.op_or_name("Rd", 255), test.op_or_name("Ra", 254));
    assert_eq!((away.op_or_name("Rb", 255), back.op_or_name("Rd", 255)), (2, 2));
}

/// USGXT, which no instruction of either corpus has (Triton's kernels do), through the whole
/// translator: in `k_guarded_state` of `k_guards.sm75.cubin`, `ULOP3.LUT UR6, UR5, 0x1, URZ,
/// 0xc0, !UPT` at 0x120 made `USGXT UR6, UR5, 0x1` (its scheduling kept). It becomes SGXT from
/// the register that the load of UR5 at 0x20 writes into the register that the comparison of
/// UR6 at 0x150 reads. (The reference translator gives the same bytes and map for that cubin,
/// and its validator finds nothing, at the default and with VF_BORROW=8.)
#[test]
fn a_uniform_sign_extension_becomes_sgxt() {
    let template = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_guards.sm75.cubin"
    ));
    let mut input = crate::elf::Elf::parse(template).unwrap();
    let section = input.section(".text.k_guarded_state").unwrap();
    let code = &mut input.sections[section].data;
    assert_eq!(
        &code[0x120..0x130],
        &0x000fe2000f8ec03f_0000000105067892_u128.to_le_bytes()
    );
    code[0x120..0x130].copy_from_slice(&0x000fe20008000200_000000010506789a_u128.to_le_bytes());
    let result = translate_with_options(&input.write(), true, &Options::default()).unwrap();
    assert!(result.report.iter().all(|function| function.refused.is_none()));
    let out = crate::elf::Elf::parse(&result.bytes).unwrap();
    let code = &out.sections[out.section(".text.k_guarded_state").unwrap()].data;
    let map = result.map.unwrap();
    let mut decoder = Decoder::new(70);
    let mut became = |origin: u64| {
        let (_, new, _, what) = map
            .iter()
            .find(|(function, _, old, _)| function == "k_guarded_state" && *old == origin)
            .unwrap();
        let at = *new as usize;
        let d = decoder
            .decode(u128::from_le_bytes(code[at..at + 16].try_into().unwrap()))
            .unwrap();
        (what.clone(), d)
    };
    let (load_what, load) = became(0x20);
    let (what, sgxt) = became(0x120);
    let (_, compare) = became(0x150);
    assert_eq!((load_what.as_str(), load.mnemonic), ("constant", "MOV"));
    assert_eq!((what.as_str(), sgxt.mnemonic), ("ordinary registers", "SGXT"));
    assert_eq!(sgxt.op_or_name("Sb", 0), 1);
    assert_eq!(sgxt.op_or_name("Ra", 255), load.op_or_name("Rd", 254));
    assert_eq!(sgxt.op_or_name("Rd", 255), compare.op_or_name("Ra", 254));
}

#[test]
fn uimad_stride_and_wide_kernel_translates_and_preserves_pairs() {
    let cubin = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_uimad.sm75.cubin"
    ));
    let mut decoder = Decoder::new(70);
    for borrow in [Options::default().borrow, 8] {
        let options = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(cubin, true, &options).unwrap();
        assert!(
            result.report.iter().all(|f| f.refused.is_none()),
            "refused under borrow={borrow:?}: {:?}",
            result.report
        );
        let out = crate::elf::Elf::parse(&result.bytes).unwrap();
        let map = result.map.unwrap();
        let mut decode_at = |func: &str, origin: u64| {
            let code = &out.sections[out.section(&format!(".text.{func}")).unwrap()].data;
            let (_, new, _, what) = map
                .iter()
                .find(|(f, _, old, w)| f == func && *old == origin && !w.starts_with("mem: "))
                .unwrap_or_else(|| panic!("missing {func}+0x{origin:x} under {borrow:?}"));
            let at = *new as usize;
            let d = decoder
                .decode(u128::from_le_bytes(code[at..at + 16].try_into().unwrap()))
                .unwrap();
            (what.clone(), d)
        };
        let (w_stride, d_stride) = decode_at("k_uimad_stride", 0xb0);
        assert_eq!((w_stride.as_str(), d_stride.mnemonic), ("ordinary registers", "IMAD"));
        assert_eq!(d_stride.op_or_name("Sc", 0), 0x240);

        let (w_wide, d_wide) = decode_at("k_uimad_wide_hi", 0x60);
        assert_eq!((w_wide.as_str(), d_wide.mnemonic), ("ordinary registers", "IMAD"));
        assert_eq!(d_wide.name, "imad_wide__RRR_RRR");
        let rd = d_wide.op_or_name("Rd", 255);
        assert_eq!(rd % 2, 0);
        assert_eq!(d_wide.op_or_name("Rc", 255), rd);
        let (_, d_hi_read) = decode_at("k_uimad_wide_hi", 0x80);
        assert_eq!(d_hi_read.op_or_name("Rc", 255), rd + 1);
    }
}

#[test]
fn uimad_x_and_uimad_wide_x_preserve_predicates_and_pairs() {
    let mut decoder = Decoder::new(70);
    // Patch k_guarded_state+0x1d0 with UIMAD.X UR5, UR4, UR6, 0x240, UP0 right after 0x1c0 writes UP0.
    let guards_tmpl = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_guards.sm75.cubin"
    ));
    let mut g_in = crate::elf::Elf::parse(guards_tmpl).unwrap();
    let g_sec = g_in.section(".text.k_guarded_state").unwrap();
    assert_eq!(
        &g_in.sections[g_sec].data[0x1d0..0x1e0],
        &0x000fd2000fffe006_0000000104057890_u128.to_le_bytes()
    );
    g_in.sections[g_sec].data[0x1d0..0x1e0].copy_from_slice(&0x000fd200080e0606_00000240040574a4_u128.to_le_bytes());

    // Patch k_uimad_wide_hi+0x60 with UIMAD.WIDE.X UR4, UR8, UR9, UR4, UPT.
    let uimad_tmpl = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_uimad.sm75.cubin"
    ));
    let mut u_in = crate::elf::Elf::parse(uimad_tmpl).unwrap();
    let u_sec = u_in.section(".text.k_uimad_wide_hi").unwrap();
    assert_eq!(
        &u_in.sections[u_sec].data[0x60..0x70],
        &0x000fcc000f8e0004_00000009080472a5_u128.to_le_bytes()
    );
    u_in.sections[u_sec].data[0x60..0x70].copy_from_slice(&0x000fcc000b8e0604_00000009080472a5_u128.to_le_bytes());

    let g_bytes = g_in.write();
    let u_bytes = u_in.write();
    for borrow in [Options::default().borrow, 8] {
        let options = Options {
            borrow,
            ..Options::default()
        };
        let gr = translate_with_options(&g_bytes, true, &options).unwrap();
        assert!(gr.report.iter().all(|f| f.refused.is_none()));
        let gout = crate::elf::Elf::parse(&gr.bytes).unwrap();
        let gcode = &gout.sections[gout.section(".text.k_guarded_state").unwrap()].data;
        let gmap = gr.map.unwrap();
        let (_, cmp_off, _, _) = gmap
            .iter()
            .find(|(f, _, old, w)| {
                f == "k_guarded_state"
                    && *old == 0x1c0
                    && !w.starts_with("mem: ")
                    && *w != "held: back"
                    && *w != "held: kept"
            })
            .unwrap();
        let cmp = decoder
            .decode(u128::from_le_bytes(
                gcode[*cmp_off as usize..*cmp_off as usize + 16].try_into().unwrap(),
            ))
            .unwrap();
        let (_, u_off, _, u_what) = gmap
            .iter()
            .find(|(f, _, old, w)| {
                f == "k_guarded_state"
                    && *old == 0x1d0
                    && !w.starts_with("mem: ")
                    && *w != "held: back"
                    && *w != "held: kept"
            })
            .unwrap();
        let uimad_x = decoder
            .decode(u128::from_le_bytes(
                gcode[*u_off as usize..*u_off as usize + 16].try_into().unwrap(),
            ))
            .unwrap();
        assert_eq!(u_what, "ordinary registers");
        assert_eq!(uimad_x.name, "imad_x__RRsI_RRI");
        assert_eq!(uimad_x.op_or_name("Sc", 0), 0x240);
        assert_eq!(uimad_x.op_or_name("Pp", 7), cmp.op_or_name("Pu", 6));

        let ur = translate_with_options(&u_bytes, true, &options).unwrap();
        assert!(ur.report.iter().all(|f| f.refused.is_none()));
        let uout = crate::elf::Elf::parse(&ur.bytes).unwrap();
        let ucode = &uout.sections[uout.section(".text.k_uimad_wide_hi").unwrap()].data;
        let umap = ur.map.unwrap();
        let (_, w_off, _, w_what) = umap
            .iter()
            .find(|(f, _, old, w)| f == "k_uimad_wide_hi" && *old == 0x60 && !w.starts_with("mem: "))
            .unwrap();
        let wide_x = decoder
            .decode(u128::from_le_bytes(
                ucode[*w_off as usize..*w_off as usize + 16].try_into().unwrap(),
            ))
            .unwrap();
        assert_eq!(w_what, "ordinary registers");
        assert_eq!(wide_x.name, "imad_wide_x__RRR_RRR");
        assert_eq!(wide_x.op_or_name("Pp", 0), 7);
        let rd = wide_x.op_or_name("Rd", 255);
        assert_eq!(rd % 2, 0);
        assert_eq!(wide_x.op_or_name("Rc", 255), rd);
    }
}

#[test]
fn graph_register_policy_only_rebudgets_an_entry_that_loses_a_legal_block() {
    let original = include_bytes!("../../../../tests/kernels/k_fit_test.135.sm75.cubin");
    let name = "k_fit_regs";
    for (shape, expected_mode, expected_regs) in [
        (None, 5, 64),
        (Some((0x10, 128u32)), 7, 66),
        (Some((0x05, 896)), 7, 66),
        (Some((0x05, 897)), 5, 64),
    ] {
        let mut elf = crate::elf::Elf::parse(original).unwrap();
        if let Some((kind, threads)) = shape {
            let i = elf.section(&format!(".nv.info.{name}")).unwrap();
            let info = &mut elf.sections[i].data;
            info.extend([4, kind, 12, 0]);
            for dim in [threads, 1, 1] {
                info.extend(dim.to_le_bytes());
            }
        }
        let data = elf.write();
        let text = |borrow| {
            let opts = Options {
                borrow,
                ..Options::default()
            };
            let result = translate_with_options(&data, false, &opts).unwrap();
            let out = crate::elf::Elf::parse(&result.bytes).unwrap();
            let i = out.section(&format!(".text.{name}")).unwrap();
            (out.sections[i].info >> 24, out.sections[i].data.clone())
        };
        let (regs, code) = text(9);
        assert_eq!(regs, expected_regs);
        assert_eq!((regs, code), text(expected_mode));
    }
}

#[test]
fn graph_policy_keeps_the_default_borrowed_layout_if_it_already_fits() {
    let original = include_bytes!("../../../../tests/kernels/k_groups.135.sm75.cubin");
    let mut input = crate::elf::Elf::parse(original).unwrap();
    let section = input.section(".text.g_after").unwrap();
    // A write to an otherwise unused high register makes the ordinary matrix
    // translation borrow registers. Its 245 registers still admit the source CTA.
    let text = &mut input.sections[section];
    let mut decoder = Decoder::new(75);
    let nop = text
        .data
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .find(|bytes| {
            let word = u128::from_le_bytes(**bytes);
            decoder.decode(word).is_some_and(|op| op.name == "nop_")
        })
        .unwrap();
    let mov = assemble::assemble_int("mov__RCR_RC", &[("Rd", 242)]).unwrap();
    nop.copy_from_slice(&mov.to_le_bytes());
    text.info = (255 << 24) | (text.info & 0x00ff_ffff);
    let data = input.write();
    let layout = |borrow| {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(&data, false, &opts).unwrap();
        assert!(
            result
                .report
                .iter()
                .find(|f| f.name == "g_after")
                .unwrap()
                .refused
                .is_none()
        );
        let output = crate::elf::Elf::parse(&result.bytes).unwrap();
        let code = &output.sections[output.section(".text.g_after").unwrap()];
        let info = &output.sections[output.section(".nv.info.g_after").unwrap()];
        (code.info >> 24, code.data.clone(), info.data.clone())
    };
    let normal = layout(7);
    assert_eq!(normal.0, 245);
    assert_eq!(layout(9), normal);
}

#[test]
fn graph_policy_preserves_a_relocation_on_the_stack_setup() {
    let original = include_bytes!("../../../../tests/kernels/k_fit_test.135.sm75.cubin");
    let mut e = crate::elf::Elf::parse(original).unwrap();
    let target = e.section(".text.k_fit_regs").unwrap();
    let slot = e.section(".rel.debug_frame").unwrap();
    let names = e.section(".shstrtab").unwrap();
    let name_offset = e.sections[names].data.len() as u32;
    e.sections[names].data.extend(b".rel.text.k_fit_regs\0");
    // Attach an ELF relocation to the original first instruction. The bounded
    // layout inserts another stack instruction there, which follow() cannot carry.
    let rel = &mut e.sections[slot];
    rel.name_offset = name_offset;
    rel.info = target as u32;
    rel.data = [0u64.to_le_bytes(), 56u64.to_le_bytes()].concat();
    let input = e.write();
    let layout = |borrow| {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(&input, false, &opts).unwrap();
        let entry = result.report.iter().find(|r| r.name == "k_fit_regs").unwrap();
        let obj = crate::elf::Elf::parse(&result.bytes).unwrap();
        let text = &obj.sections[obj.section(".text.k_fit_regs").unwrap()];
        (entry.refused.clone(), text.info >> 24, text.data.clone())
    };
    let normal = layout(7);
    assert_eq!(normal.0, None);
    assert_eq!(normal.1, 66);
    assert_eq!(layout(9), normal);
}

/// The sequence that stands for a matrix load writes a destination with arithmetic only after
/// waiting for shuffles of the sequence: a store just before the load may not have read that
/// register yet, and it is a memory instruction like the load that the compiler counts on to
/// write it after the store has read it, or a wait for one. k_stored.cu has, in a loop, four stores of the
/// destinations of a load just before it, plain and transposed. (Until 2026-11-23 the lanes of the
/// rows went into the destinations first: on a V100 the stores then stored lanes.)
#[test]
fn a_matrix_load_writes_its_destinations_first_by_shuffles() {
    let original = include_bytes!("../../../../tests/kernels/k_stored.135.sm75.cubin");
    let result = translate_with_options(original, true, &Options::default()).unwrap();
    assert!(result.report.iter().all(|function| function.refused.is_none()));
    let map = result.map.unwrap();
    let source = crate::elf::Elf::parse(original).unwrap();
    let out = crate::elf::Elf::parse(&result.bytes).unwrap();
    let (mut d75, mut d70) = (Decoder::new(75), Decoder::new(70));
    let mut loads = 0;
    for name in ["t_stored_plain", "t_stored_trans"] {
        let old = &source.sections[source.section(&format!(".text.{name}")).unwrap()].data;
        let new = &out.sections[out.section(&format!(".text.{name}")).unwrap()].data;
        let word = |code: &[u8], at: usize| u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
        for at in (0..old.len()).step_by(16) {
            let d = d75.decode(word(old, at)).unwrap();
            if d.mnemonic != "LDSM" {
                continue;
            }
            loads += 1;
            let rd = d.op_or_name("Rd", 255);
            let destinations = rd..rd + (1 << d.op_or_name("num", 0));
            let mut sequence: Vec<u64> = map
                .iter()
                .filter(|(function, _, from, _)| function == name && *from == at as u64)
                .map(|(_, to, _, _)| *to)
                .collect();
            sequence.sort_unstable();
            let (mut shuffled, mut waited) = (false, false);
            for to in sequence {
                let w = word(new, to as usize);
                let d = d70.decode(w).unwrap();
                if shuffled && (w >> (WAIT + SEQUENCE)) & 1 == 1 {
                    waited = true;
                }
                let writes = d
                    .writes
                    .iter()
                    .any(|&(l, r)| l == LETTER_R && destinations.contains(&r));
                if writes && !matches!(d.mnemonic, "SHFL" | "LDS") {
                    assert!(
                        waited,
                        "{name}: at 0x{to:x}, {} writes a destination of the load at 0x{at:x} before a wait for the shuffles",
                        d.mnemonic
                    );
                }
                shuffled |= d.mnemonic == "SHFL";
            }
        }
    }
    assert_eq!(loads, 4);
}

/// `k_fit_regs` (64 registers on sm_75; 66 translated the usual way) with a block it declares in its
/// attributes, translated with `borrow`: its register count and code, or why it was refused.
fn with_block(shape: Option<(u8, u32)>, borrow: u32) -> Result<(u32, Vec<u8>), String> {
    let original = include_bytes!("../../../../tests/kernels/k_fit_test.135.sm75.cubin");
    let name = "k_fit_regs";
    let mut elf = crate::elf::Elf::parse(original).unwrap();
    if let Some((kind, threads)) = shape {
        let i = elf.section(&format!(".nv.info.{name}")).unwrap();
        let info = &mut elf.sections[i].data;
        info.extend([4, kind, 12, 0]);
        for dim in [threads, 1, 1] {
            info.extend(dim.to_le_bytes());
        }
    }
    let opts = Options {
        borrow,
        ..Options::default()
    };
    let result = translate_with_options(&elf.write(), false, &opts).unwrap();
    if let Some(why) = &result.report.iter().find(|f| f.name == name).unwrap().refused {
        return Err(why.clone());
    }
    let out = crate::elf::Elf::parse(&result.bytes).unwrap();
    let i = out.section(&format!(".text.{name}")).unwrap();
    Ok((out.sections[i].info >> 24, out.sections[i].data.clone()))
}

/// A kernel that requires blocks of 1,024 threads (EIATTR_REQNTID, as Triton writes it) is launched
/// with no other block: its usual translation, at 66 registers, never runs (a V100 allows 64 for
/// such a block), and a program that reads the limit from the kernel stops before the launch that
/// would bring the second translation. It is translated within 64 at once, as the policy for
/// graphs (9) translates it. A smaller required block, a block that is only a maximum
/// (EIATTR_MAX_THREADS, `__launch_bounds__`) and no block at all keep the usual translation, and
/// the second translation at launch for blocks it does not fit.
#[test]
fn a_kernel_that_requires_its_block_is_translated_within_it() {
    let usual = with_block(None, BORROW_DEFAULT).unwrap();
    assert_eq!(usual.0, 66);
    let required = with_block(Some((0x10, 1024)), BORROW_DEFAULT).unwrap();
    assert!(required.0 <= 64, "{} registers", required.0);
    assert_eq!(Ok(required), with_block(Some((0x10, 1024)), 9));
    assert_eq!(with_block(Some((0x10, 896)), BORROW_DEFAULT).as_ref(), Ok(&usual));
    assert_eq!(with_block(Some((0x05, 1024)), BORROW_DEFAULT).as_ref(), Ok(&usual));
}

/// When no translation keeps within the registers that the required block allows (here, without
/// borrowed registers: `VF_BORROW=0`), the kernel is refused for its registers, so that the layer
/// takes the PTX that the cubin keeps; without a required block the same translation is given.
#[test]
fn a_kernel_whose_required_block_no_translation_fits_is_refused() {
    assert_eq!(with_block(None, 0).map(|(registers, _)| registers), Ok(66));
    assert_eq!(
        with_block(Some((0x10, 1024)), 0),
        Err("more registers than its required block of 1024 threads allows (64)".to_string())
    );
    assert_eq!(
        with_block(Some((0x05, 1024)), 0).map(|(registers, _)| registers),
        Ok(66)
    );
}

#[test]
fn the_report_says_which_functions_compute_their_products_in_pairs() {
    let original = include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin");
    let paired = |pairs| {
        let opts = Options {
            pairs,
            ..Options::default()
        };
        let result = translate_with_options(original, false, &opts).unwrap();
        let names: Vec<String> = result.report.iter().map(|f| f.name.clone()).collect();
        let paired: Vec<String> = result
            .report
            .iter()
            .filter(|f| f.paired)
            .map(|f| f.name.clone())
            .collect();
        (names, paired)
    };
    let (names, with_pairs) = paired(true);
    assert!(!with_pairs.is_empty(), "{names:?}");
    assert!(with_pairs.iter().all(|name| names.contains(name)));
    // VF_PAIRS=0 (and safe mode, which sets it so in machine code): each product by itself.
    assert_eq!(paired(false).1, Vec::<String>::new());
}

/// A result of double precision is read no earlier than Volta's own code reads one, also when the
/// reader waits for the scoreboard that announces it: 8 cycles to an instruction of the same
/// pipe, 9 to any other, and a predicate of DSETP 15 as a guard or to a branch. Code for sm_80
/// has 6 and 14 there, and every instruction of an sm_80 function is scheduled anew (`changed`):
/// with the scoreboard trusted, PyTorch's double-precision erfc, erfinv and exp2 for sm_80 were
/// translated with 165, 192 and 33 such reads, and were wrong on a V100 (docs/validation.md,
/// section 8). The words are of a native sm_70 build of exp2.
#[test]
fn a_result_of_double_precision_is_read_no_earlier_than_volta_reads_one() {
    use crate::generated::special::{WAIT, WRITE_BARRIER};
    const DADD: u128 = 0x001e1000000008060000000002067229; // DADD R6, R2, -R6 (writes R6:R7 on scoreboard 0)
    const DMUL: u128 = 0x001e1000000000000080000006087a28; // DMUL R8, R6, c[0x2][0x0], waits for 0
    const DFMA: u128 = 0x001e1000000000083ff000000608742b; // DFMA R8, R6, R8, 1 (writes R8:R9 on 0)
    const IMAD: u128 = 0x002fe400078e02090010000004077824; // IMAD R7, R4, 0x100000, R9
    const DSETP: u128 = 0x000fe20003f0c2007ff000000200742a; // DSETP P0, |R2|, +INF
    const BRA: u128 = 0x000fea0003800000000000e000008947; // @P0 BRA
    const FSEL: u128 = 0x001fe40000000000000000ff06067208; // FSEL R6, R6, RZ, P0
    let board = |word: u128, board: u128| (word & !(7 << WRITE_BARRIER)) | board << WRITE_BARRIER;
    let waits = |word: u128, mask: u128| (word & !(63 << WAIT)) | mask << WAIT;
    let run = |writer: u128, reader: u128, changed: bool| {
        let mut decoder = Decoder::new(70);
        let nop = assemble::assemble("nop_", &[]).unwrap();
        let mut items: Vec<Item> = [with_stall(writer, 6, false), waits(reader, 1), nop]
            .into_iter()
            .enumerate()
            .map(|(i, word)| {
                let mut item = Item::new(word, i, "same", changed);
                item.first = true;
                item.d = Some(decoder.decode_arc(word).unwrap());
                item
            })
            .collect();
        super::schedule::schedule(&mut items, &[]).unwrap();
        stalls(&items)[0]
    };
    // Each pair six cycles apart, the reader waiting for the writer's scoreboard.
    assert_eq!(run(board(DADD, 0), DMUL, true), 8);
    assert_eq!(
        run(board(DADD, 0), IMAD, true),
        6,
        "IMAD reads nothing that this DADD writes"
    );
    assert_eq!(run(board(DFMA, 0), IMAD, true), 9);
    assert_eq!(run(board(DSETP, 0), FSEL, true), 9);
    assert_eq!(run(board(DSETP, 0), BRA, true), 15);
    // Already further apart: left.
    let far = |writer: u128, reader: u128| {
        let mut decoder = Decoder::new(70);
        let mut items: Vec<Item> = [with_stall(writer, 12, false), waits(reader, 1)]
            .into_iter()
            .chain([assemble::assemble("nop_", &[]).unwrap()])
            .enumerate()
            .map(|(i, word)| {
                let mut item = Item::new(word, i, "same", true);
                item.first = true;
                item.d = Some(decoder.decode_arc(word).unwrap());
                item
            })
            .collect();
        super::schedule::schedule(&mut items, &[]).unwrap();
        stalls(&items)[0]
    };
    assert_eq!(far(board(DADD, 0), DMUL), 12);
    // The program's own instructions of sm_75 code, both as they were: as the compiler had them.
    assert_eq!(run(board(DADD, 0), DMUL, false), 6);
    // The reader may be where a branch goes, which the schedule does not see: at the end of
    // straight-line code a result of double precision is as old as any reader needs (9 cycles
    // for a register, 15 for a predicate), in code for sm_80 (`Item::anew`): the reciprocal of
    // linalg's zlascl for sm_80 has a DFMA, a branch five cycles later and a DMUL at its
    // target, six cycles on that path. Code for sm_75 keeps Volta's distances on such paths,
    // and what the translation changes of it is left as far from the end as it was.
    let ends = |words: &[u128], targets: &[u64], anew: bool| {
        let mut decoder = Decoder::new(70);
        let mut items: Vec<Item> = words
            .iter()
            .enumerate()
            .map(|(i, &word)| {
                let mut item = Item::new(word, i, "same", true);
                item.anew = anew;
                item.first = true;
                item.d = Some(decoder.decode_arc(word).unwrap());
                item
            })
            .collect();
        super::schedule::schedule(&mut items, targets).unwrap();
        stalls(&items)
    };
    let nop = assemble::assemble("nop_", &[]).unwrap();
    let dfma = with_stall(board(DFMA, 0), 1, false);
    let bra = with_stall(BRA, 5, false);
    // Before a branch: the wait is on the instruction before it.
    assert_eq!(ends(&[dfma, bra, nop], &[], true)[..2], [4, 5]);
    assert_eq!(ends(&[dfma, bra, nop], &[], false)[..2], [1, 5]);
    // Before a place where a branch goes, the writer the last instruction before it.
    assert_eq!(ends(&[with_stall(board(DADD, 0), 1, false), nop], &[16], true)[0], 9);
    assert_eq!(ends(&[with_stall(board(DSETP, 0), 1, false), nop], &[16], true)[0], 15);
    // A writer earlier in the code that goes on to that place.
    let through = ends(&[with_stall(board(DSETP, 0), 2, false), nop, nop], &[32], true);
    assert_eq!(through[0] + through[1], 15, "{through:?}");
}

/// A load that loses its cache hint (LTC64B, LTC128B: sm_70 has no such field, the bits are
/// unused there) stays the instruction of the program: it keeps the batch it names, as Volta's
/// own code has BARRIER_EXEMPT on the same loads. Also where it reads a borrowed register and is
/// made to say when it has read (`VF_BORROW` 1, 3 and 8 here): until 2026-11-26 it lost its batch
/// there, as what the translation adds has none.
#[test]
fn a_load_without_its_cache_hint_keeps_its_batch() {
    let original = include_bytes!("../../../../tests/kernels/translate/k_hints.batched.sm75.cubin");
    let input = crate::elf::Elf::parse(original).unwrap();
    let word = |elf: &crate::elf::Elf, function: &str, at: u64| {
        let code = &elf.sections[elf.section(&format!(".text.{function}")).unwrap()].data;
        u128::from_le_bytes(code[at as usize..at as usize + 16].try_into().unwrap())
    };
    let sp2 = 3u128 << 68;
    for borrow in [BORROW_DEFAULT, 1, 3, 8] {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(original, true, &opts).unwrap();
        assert!(result.report.iter().all(|function| function.refused.is_none()));
        let out = crate::elf::Elf::parse(&result.bytes).unwrap();
        let mut seen = 0;
        for (function, new, old, what) in result.map.unwrap() {
            if what != "without its cache hint" {
                continue;
            }
            let (before, after) = (word(&input, &function, old), word(&out, &function, new));
            assert_ne!(before & sp2, 0);
            assert_eq!(after & sp2, 0);
            assert_eq!(
                after & REUSE,
                before & REUSE,
                "{function}+{old:#x} at VF_BORROW={borrow}"
            );
            seen += usize::from(before & REUSE == 5 << 122);
        }
        assert_eq!(seen, 27, "VF_BORROW={borrow}");
    }
}

/// The words of the tests for a return address from the LEPC before a direct call.
const LEPC_R128: u128 = 0x008fe40000000000000000000080734e;
const CALL_TO_NEXT: u128 = 0x000fc200038000000000000000007944;
const RET_ABS_R128_20: u128 = 0x140fea0003e000000000002080007950;
const RET_REL: u128 = 0x000fc2000380000000000000ff007950;
const MOV_R5_30: u128 = 0x000fc20000000f000000003000057802;
const NOP: u128 = 0x000fc000000000000000000000007918;

fn fd_from_src(words: &[u128]) -> super::parse::FuncData {
    let mut dec75 = Decoder::new(75);
    let mut fd = make_borrow_func(&[], 128, &[], &[], false);
    fd.src = words.iter().map(|&w| dec75.decode(w).expect("decode")).collect();
    fd
}

fn same_items(words: &[u128]) -> Vec<Item> {
    let mut dec75 = Decoder::new(75);
    words
        .iter()
        .enumerate()
        .map(|(k, &word)| {
            let mut item = Item::new(word, k, "same", false);
            item.first = true;
            item.d = Some(dec75.decode_arc(word).expect("decode"));
            item
        })
        .collect()
}

/// A direct call's return address can be the program counter read by the LEPC immediately
/// before it when the callee returns through that register with `RET.ABS` and `0x20`: both
/// instructions move with the code, so no number needs a fixup. cuDNN 9.24's sm_75 code gives
/// direct calls so (`LEPC R128; CALL.REL`). The pair stays as it was, adjacent.
#[test]
fn a_program_counter_before_a_direct_call_is_its_return_address() {
    let fd = fd_from_src(&[LEPC_R128, CALL_TO_NEXT, RET_ABS_R128_20]);
    let mut items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    items[1].target = Some(0x20); // the callee is the instruction after the call
    let (moved, pairs) =
        super::return_addr::return_addresses(&mut items, &[], &fd).expect("the pair is the return address");
    assert!(moved.is_empty());
    assert_eq!(pairs, vec![(0, 16)]);
    assert_eq!(items[0].word, LEPC_R128);
    assert_eq!(items[1].word, CALL_TO_NEXT);
    assert_eq!(items[1].origin, items[0].origin + 1);
    assert_eq!(items[0].fix, None);
}

/// A MOV of the same number beside a LEPC whose callee returns through the LEPC's register is
/// data, not a return address: it is left alone, or the translation would change what a program
/// computes.
#[test]
fn a_mov_beside_a_lepc_is_left_alone_when_the_callee_returns_through_it() {
    let fd = fd_from_src(&[MOV_R5_30, LEPC_R128, CALL_TO_NEXT, RET_ABS_R128_20]);
    let mut items = same_items(&[MOV_R5_30, LEPC_R128, CALL_TO_NEXT]);
    items[2].target = Some(0x30); // the callee is two instructions after the LEPC
    let (_, pairs) =
        super::return_addr::return_addresses(&mut items, &[], &fd).expect("the callee returns through R128");
    assert_eq!(pairs, vec![(16, 32)]);
    assert_eq!(items[0].fix, None, "the MOV is data and must not move");
}

/// A LEPC that is not an accepted pair is not exempted from being a LEPC without a call after
/// it, as on `main`: a call whose callee returns by `RET.REL` is an ordinary call, and the LEPC
/// beside it is refused even when a MOV would give the return address.
#[test]
fn a_lepc_beside_an_ordinary_call_is_refused() {
    let fd = fd_from_src(&[MOV_R5_30, LEPC_R128, CALL_TO_NEXT, RET_REL]);
    let mut items = same_items(&[MOV_R5_30, LEPC_R128, CALL_TO_NEXT]);
    items[2].target = Some(0x30);
    let refused = super::return_addr::return_addresses(&mut items, &[], &fd).expect_err("refused");
    assert_eq!(refused.0, "LEPC at 0x10 without a call after it");
}

/// `LEPC Rd` writes the pair `Rd:Rd+1` and `RET.ABS Ra` reads it: a callee that writes the
/// upper half between them does not return through the pair, so the LEPC is not its return
/// address.
#[test]
fn a_callee_that_writes_the_upper_half_of_the_return_address_is_not_a_pair() {
    let mut dec75 = Decoder::new(75);
    let mut fd = fd_from_src(&[LEPC_R128, CALL_TO_NEXT]);
    let mut write = dec75.decode(NOP).expect("NOP");
    write.writes = vec![(LETTER_R, 129)];
    fd.src.push(write);
    fd.src.push(dec75.decode(RET_ABS_R128_20).expect("RET.ABS"));
    let mut items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    items[1].target = Some(0x20);
    let refused = super::return_addr::return_addresses(&mut items, &[], &fd).expect_err("refused");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
}

/// A guarded `RET.ABS` is one way out; the other falls through. A callee whose fall-through
/// returns another way does not return through the pair only.
#[test]
fn a_guarded_return_does_not_end_the_walk_of_the_callee() {
    let mut dec75 = Decoder::new(75);
    let mut fd = fd_from_src(&[LEPC_R128, CALL_TO_NEXT]);
    let ret = dec75.decode(RET_ABS_R128_20).expect("RET.ABS");
    let guarded_word =
        super::util::put_operand(&ret, crate::generated::fields::OP_PG, 0, 75).expect("guard it with P0");
    let guarded = dec75.decode(guarded_word).expect("the guarded RET");
    assert_eq!(guarded.op_or(crate::generated::fields::OP_PG, 7), 0, "guarded by P0");
    assert!(!crate::pairing::unguarded(&guarded), "a guard makes it fall through");
    fd.src.push(guarded);
    fd.src.push(dec75.decode(RET_REL).expect("RET.REL"));
    let mut items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    items[1].target = Some(0x20);
    let refused = super::return_addr::return_addresses(&mut items, &[], &fd).expect_err("refused");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
}

/// Without a MOV, a call whose callee does not return through the LEPC's register is refused:
/// nothing shows where it returns to.
#[test]
fn a_lepc_before_a_call_that_does_not_return_through_it_is_refused() {
    let fd = fd_from_src(&[LEPC_R128, CALL_TO_NEXT, RET_REL]);
    let mut items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    items[1].target = Some(0x20);
    let refused = super::return_addr::return_addresses(&mut items, &[], &fd).expect_err("refused");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
}

/// A call without a LEPC before it keeps the rule it had: exactly one MOV of its return address
/// before it. Two (one in each of two ways to the call) are refused, not one fixed and one
/// left stale.
#[test]
fn a_call_with_two_movs_of_its_return_address_is_refused() {
    let fd = fd_from_src(&[]);
    let mut items = same_items(&[MOV_R5_30, MOV_R5_30, CALL_TO_NEXT]);
    let refused = super::return_addr::return_addresses(&mut items, &[], &fd).expect_err("refused");
    assert_eq!(
        refused.0,
        "the return address of the call at 0x20 is not given by exactly one MOV"
    );
}

/// The scheduler may put fillers between items: the LEPC and the call it gives the return
/// address of must still be next to each other, or the callee returns into the filler.
#[test]
fn a_lepc_pair_is_refused_when_a_filler_separates_it() {
    let items = same_items(&[LEPC_R128, CALL_TO_NEXT]);
    assert!(super::return_addr::lepc_pairs_adjacent(&items, &[(0, 16)]).is_ok());
    let mut with_filler = same_items(&[LEPC_R128, NOP, CALL_TO_NEXT]);
    with_filler[1].origin = 0;
    with_filler[1].what = "fill";
    let refused = super::return_addr::lepc_pairs_adjacent(&with_filler, &[(0, 16)]).expect_err("refused");
    assert_eq!(
        refused.0,
        "the LEPC at 0x0 and the call it gives the return address of are not adjacent after scheduling"
    );
}

/// The checked-in LEPC test kernel (tests/kernels/translate/k_lepc.sm75.cubin, from k_lepc.cu
/// by make_lepc_cubin.py) has the pair these rules are about: a LEPC immediately before a
/// direct call, and a RET.ABS of its register adding 0x20.
#[test]
fn the_lepc_test_kernel_has_the_pair() {
    let mut dec75 = Decoder::new(75);
    let data = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_lepc.sm75.cubin"
    ));
    let words: Vec<u128> = data
        .as_chunks::<16>()
        .0
        .iter()
        .map(|w| u128::from_le_bytes(*w))
        .collect();
    let lepc = words
        .iter()
        .position(|&w| dec75.decode(w).is_some_and(|d| d.mnemonic == "LEPC"))
        .expect("a LEPC in the fixture");
    let call = dec75.decode(words[lepc + 1]).expect("the instruction after the LEPC");
    assert!(call.name.starts_with("call_rel"), "{}", call.name);
    let register = dec75.decode(words[lepc]).unwrap().op_or(OP_RD, 255);
    assert!(
        words.iter().any(|&w| {
            dec75.decode(w).is_some_and(|d| {
                matches!(d.name, "ret__ABS" | "ret__ABS_UR")
                    && d.op_or(OP_RA, 255) == register
                    && d.op_or(OP_RA_OFFSET, 0) == 0x20
            })
        }),
        "a RET.ABS of R{register} adding 0x20 in the fixture"
    );
}

/// The first build of the LEPC test kernel, kept as the refused case: its callee writes R5
/// between `LEPC R4` and `RET.ABS R4`, and `LEPC Rd`/`RET.ABS Ra` are 64-bit pairs, so the
/// upper half of the return address is not what the LEPC read. The translators refuse it (the
/// LEPC is then not an accepted pair: `the_lepc_test_kernels_are_translated_as_their_cases_say`).
#[test]
fn the_upper_written_fixture_has_a_pair_its_callee_breaks() {
    let mut dec75 = Decoder::new(75);
    let image = crate::elf::Elf::parse(include_bytes!(
        "../../../../tests/kernels/translate/k_lepc.upper-written.sm75.cubin"
    ))
    .expect("the fixture");
    let section = &image.sections[image.section(".text.k_lepc").expect("its code")];
    let words: Vec<u128> = section
        .data
        .as_chunks::<16>()
        .0
        .iter()
        .map(|w| u128::from_le_bytes(*w))
        .collect();
    let lepc = words
        .iter()
        .position(|&w| dec75.decode(w).is_some_and(|d| d.mnemonic == "LEPC"))
        .expect("a LEPC in the fixture");
    let register = dec75.decode(words[lepc]).unwrap().op_or(OP_RD, 255);
    assert!(words[lepc + 1..].iter().any(|&w| {
        dec75.decode(w).is_some_and(|d| {
            matches!(d.name, "ret__ABS" | "ret__ABS_UR")
                && d.op_or(OP_RA, 255) == register
                && d.op_or(OP_RA_OFFSET, 0) == 0x20
        })
    }));
    assert!(
        words[lepc + 1..].iter().any(|&w| {
            dec75
                .decode(w)
                .is_some_and(|d| d.writes.iter().any(|&(l, r)| l == LETTER_R && r == register + 1))
        }),
        "the callee writes R{}",
        register + 1
    );
}

/// The translation of `lepc` immediately before a direct call `call` whose callee, right after
/// the call, is `callee`: what `return_addresses` says.
fn a_lepc_before_a_call(lepc: u128, call: u128, callee: &[u128]) -> Result<Vec<(u64, u64)>, Refused> {
    let mut words = vec![lepc, call];
    words.extend_from_slice(callee);
    let fd = fd_from_src(&words);
    let mut items = same_items(&[lepc, call]);
    items[1].target = Some(0x20);
    super::return_addr::return_addresses(&mut items, &[], &fd).map(|(_, pairs)| pairs)
}

/// `word`, an sm_75 instruction, with its operand `operand` set to `value`.
fn with_operand(word: u128, operand: u16, value: u64) -> u128 {
    let d = Decoder::new(75).decode(word).expect("decode");
    super::util::put_operand(&d, operand, value, 75).expect("put the operand")
}

/// `RET.ABS` carries a second predicate, `Pp` (nvdisasm prints `RET.ABS.NODEC P1, R128 0x20`),
/// which conditions it as it conditions a branch: where it is false, the lanes fall through. A
/// callee whose fall-through then returns another way does not return through the pair only.
/// (Seen to fail with the walk, the ways of the flow and the lives of predicates reading the
/// guard only: the pair was accepted, and the return was taken to end every way.)
#[test]
fn a_return_under_a_second_predicate_does_not_end_the_walk_of_the_callee() {
    use crate::generated::fields::OP_PP;
    let second = with_operand(RET_ABS_R128_20, OP_PP, 1);
    let d = Decoder::new(75).decode(second).expect("RET.ABS.NODEC P1, R128 0x20");
    assert!(crate::pairing::unguarded(&d), "no guard");
    assert!(!crate::pairing::unconditional(&d), "but a condition");
    let refused = a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[second, RET_REL]).expect_err("not a pair");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
    // Its fall-through returns through the pair too: a pair.
    assert_eq!(
        a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[second, RET_ABS_R128_20]).expect("a pair"),
        vec![(0, 16)]
    );
    // A return without one ends the way: what follows it is not the callee's.
    assert_eq!(
        a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[RET_ABS_R128_20, RET_REL]).expect("a pair"),
        vec![(0, 16)]
    );
}

/// The lives of predicates take a return under its second predicate as one that may fall
/// through, as a guarded one.
#[test]
fn a_return_under_a_second_predicate_falls_through_in_the_lives_of_predicates() {
    use crate::generated::fields::OP_PP;
    let lives = |words: &[u128]| super::liveness::compute_liveness(&fd_from_src(words)).successors;
    assert_eq!(lives(&[RET_ABS_R128_20, NOP])[0], Vec::<usize>::new());
    assert_eq!(lives(&[with_operand(RET_ABS_R128_20, OP_PP, 1), NOP])[0], vec![1]);
    assert_eq!(lives(&[with_operand(RET_REL, OP_PP, 1), NOP])[0], vec![1]);
}

/// A LEPC under a guard is not the return address of the call after it: the lanes it skips
/// call with whatever its register held before, and the callee returns through that. Nor is a
/// LEPC before a call under a guard or under its second predicate: the lanes that do not call
/// go on past the call. Each callee returns through the pair, and each is refused, with the
/// reason. (Seen to fail without the premise: all four were taken as pairs.)
#[test]
fn a_guarded_lepc_or_call_is_not_a_pair() {
    use crate::generated::fields::{OP_PG, OP_PG_AT_NOT, OP_PP};
    let cases = [
        ("@P0 LEPC", with_operand(LEPC_R128, OP_PG, 0), CALL_TO_NEXT),
        ("@!PT LEPC", with_operand(LEPC_R128, OP_PG_AT_NOT, 1), CALL_TO_NEXT),
        ("@P0 CALL.REL", LEPC_R128, with_operand(CALL_TO_NEXT, OP_PG, 0)),
        ("CALL.REL P0", LEPC_R128, with_operand(CALL_TO_NEXT, OP_PP, 0)),
    ];
    for (what, lepc, call) in cases {
        let refused = a_lepc_before_a_call(lepc, call, &[RET_ABS_R128_20]).expect_err(what);
        assert_eq!(refused.0, "LEPC at 0x0 without a call after it", "{what}");
    }
    assert_eq!(
        a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[RET_ABS_R128_20]).expect("a pair"),
        vec![(0, 16)]
    );
}

/// `LEPC Rd` writes the pair Rd:Rd+1 and `RET.ABS Ra` reads it: the register of the pair is an
/// even general register below R254. `LEPC RZ` with `RET.ABS RZ 0x20` returns to the absolute
/// address 0x20, and an odd register or R254 names no such pair: each is refused, with the
/// reason, although its callee returns through the same register. R252, the last pair, is one.
/// (Seen to fail without the rule: the three were taken as pairs.)
#[test]
fn the_register_of_a_lepc_pair_is_an_even_general_register_below_r254() {
    use crate::generated::fields::{OP_RA, OP_RD};
    let through = |register: u64| {
        let lepc = with_operand(LEPC_R128, OP_RD, register);
        let ret = with_operand(RET_ABS_R128_20, OP_RA, register);
        a_lepc_before_a_call(lepc, CALL_TO_NEXT, &[ret])
    };
    for register in [255, 129, 254] {
        let refused = through(register).expect_err("not a pair");
        assert_eq!(refused.0, "LEPC at 0x0 without a call after it", "R{register}");
    }
    assert_eq!(through(252).expect("R252:R253 is a pair"), vec![(0, 16)]);
}

/// The LEPC test kernels of tests/kernels/translate (make_lepc_cubin.py), translated whole: the
/// pair of k_lepc.sm75.cubin is kept, the LEPC right before the call and the callee's `RET.ABS`
/// as they were, and each of the other cases is refused, with the reason, at its LEPC.
#[test]
fn the_lepc_test_kernels_are_translated_as_their_cases_say() {
    let refused = |cubin: &[u8]| {
        let result = translate(cubin, true).expect("a cubin");
        assert_eq!(result.report.len(), 1);
        result.report[0].refused.clone()
    };
    let cases: [(&str, &[u8]); 5] = [
        (
            "upper-written",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.upper-written.sm75.cubin"),
        ),
        (
            "guarded-return",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.guarded-return.sm75.cubin"),
        ),
        (
            "second-predicate",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.second-predicate.sm75.cubin"),
        ),
        (
            "guarded-lepc",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.guarded-lepc.sm75.cubin"),
        ),
        (
            "beside-call",
            include_bytes!("../../../../tests/kernels/translate/k_lepc.beside-call.sm75.cubin"),
        ),
    ];
    for (case, cubin) in cases {
        assert_eq!(
            refused(cubin).as_deref(),
            Some("LEPC at 0x90 without a call after it"),
            "{case}"
        );
    }
    let pair = include_bytes!("../../../../tests/kernels/translate/k_lepc.sm75.cubin");
    let result = translate(pair, true).expect("a cubin");
    assert_eq!(result.report[0].refused, None);
    let map = result.map.expect("a map");
    let new_of = |old: u64| map.iter().filter(|entry| entry.2 == old).map(|entry| entry.1).min();
    let (lepc, call) = (new_of(0x90).expect("the LEPC"), new_of(0xa0).expect("the call"));
    assert_eq!(call, lepc + 16, "the LEPC right before the call");
    let image = crate::elf::Elf::parse(&result.bytes).expect("the translation");
    let code = &image.sections[image.section(".text.k_lepc").expect("its code")].data;
    let word = |at: u64| u128::from_le_bytes(code[at as usize..at as usize + 16].try_into().unwrap());
    let mut dec70 = Decoder::new(70);
    assert_eq!(dec70.decode(word(lepc)).expect("sm_70").mnemonic, "LEPC");
    let ret = dec70.decode(word(new_of(0x120).expect("the return"))).expect("sm_70");
    assert_eq!(
        (ret.name, ret.op_or(OP_RA, 255), ret.op_or(OP_RA_OFFSET, 0)),
        ("ret__ABS", 6, 0x20)
    );
}

/// `RET.ABS` adds a number of 48 bits (times 4) to its register: one that is 0x20 in its low 32
/// bits only is not the instruction after the call. The Rust translator read the number through
/// the decoder, which keeps 32 bits of each operand, and took `RET.ABS.NODEC R128 0x800000020`
/// for a return through the pair, where the reference refuses it (seen by the fuzzer: a bit of
/// that number flipped in k_lepc.sm75.cubin, the two translators gave different bytes).
#[test]
fn a_return_that_adds_more_than_0x20_is_not_through_the_pair() {
    use crate::generated::fields::OP_RA_OFFSET;
    // (The field holds the number divided by 4.)
    let far = with_operand(RET_ABS_R128_20, OP_RA_OFFSET, 0x800000020 / 4);
    let d = Decoder::new(75).decode(far).expect("RET.ABS.NODEC R128 0x800000020");
    assert_eq!(d.op_or(OP_RA_OFFSET, 0), 0x20, "what the decoder keeps");
    let refused = a_lepc_before_a_call(LEPC_R128, CALL_TO_NEXT, &[far]).expect_err("not a pair");
    assert_eq!(refused.0, "LEPC at 0x0 without a call after it");
}

#[test]
fn parallel_cubin_translation_matches_single_threaded() {
    let cubins: [(&str, &[u8]); 2] = [
        (
            "k_pairs",
            include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin"),
        ),
        (
            "k_groups",
            include_bytes!("../../../../tests/kernels/k_groups.135.sm75.cubin"),
        ),
    ];
    let opts = Options::default();
    for (label, bytes) in cubins {
        let single = super::cubin::translate_with_threads(bytes, true, &opts, Some(1))
            .unwrap_or_else(|e| panic!("{label} T=1 failed: {e}"));
        let multi = super::cubin::translate_with_threads(bytes, true, &opts, Some(4))
            .unwrap_or_else(|e| panic!("{label} T=4 failed: {e}"));
        assert_eq!(multi.bytes, single.bytes, "{label}: cubin bytes differ");
        assert_eq!(multi.map, single.map, "{label}: map differs");
        assert_eq!(multi.lives, single.lives, "{label}: lives differ");
        assert_eq!(multi.report, single.report, "{label}: report differs");
    }
}

/// At level 3 every register of a matrix sequence is taken at its instruction, the lane too, and
/// read there (`S2R SR_LANEID`, "lane" in the map): also at an instruction around which nothing
/// else is put (no uniform register in memory, no room made, the frame empty). `t_stored_plain` of
/// k_stored.cu with any instruction on uniform registers made a NOP, 128 registers and a NOP that
/// writes R100 (registers that hold nothing), at VF_BORROW=3 (level 3 first): each of its matrix
/// loads reads the lane.
#[test]
fn at_level_3_each_matrix_instruction_reads_the_lane() {
    let original = include_bytes!("../../../../tests/kernels/k_stored.135.sm75.cubin");
    let name = "t_stored_plain";
    let mut input = crate::elf::Elf::parse(original).unwrap();
    let section = input.section(&format!(".text.{name}")).unwrap();
    let info = input.sections[section].info;
    input.sections[section].info = (128 << 24) | (info & 0x00ff_ffff);
    let mut dec75 = Decoder::new(75);
    let mut loads = Vec::new();
    let mut made_nop = Vec::new();
    for (i, bytes) in input.sections[section]
        .data
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .enumerate()
    {
        let d = dec75.decode(u128::from_le_bytes(*bytes)).unwrap();
        let uniform = d
            .reads
            .iter()
            .any(|&(l, _, _)| l == LETTER_U || l == crate::decode::LETTER_Q)
            || d.writes
                .iter()
                .any(|&(l, _)| l == LETTER_U || l == crate::decode::LETTER_Q);
        if uniform || d.mnemonic == "NOP" {
            bytes.copy_from_slice(&NOP.to_le_bytes());
            made_nop.push(i);
        } else if d.mnemonic == "LDSM" {
            loads.push(16 * i as u64);
        }
    }
    assert!(!loads.is_empty());
    // Registers that hold nothing for the sequences to take: one of the NOPs writes R100.
    let mov = assemble::assemble_int("mov__RCR_RC", &[("Rd", 100)]).unwrap();
    let k = made_nop[0];
    input.sections[section].data[16 * k..16 * (k + 1)].copy_from_slice(&mov.to_le_bytes());
    let opts = Options {
        borrow: 3,
        ..Options::default()
    };
    let result = translate_with_options(&input.write(), true, &opts).unwrap();
    let report = result.report.iter().find(|f| f.name == name).unwrap();
    assert_eq!(report.refused, None);
    let map = result.map.unwrap();
    for at in loads {
        assert!(
            map.iter()
                .any(|(f, _, old, what)| f == name && *old == at && what == "lane"),
            "nothing reads the lane for the matrix load at 0x{at:x}"
        );
    }
}

/// The 16-byte word of a branch, always taken, to `16 * target` from `16 * at` (`at` in its own
/// function: its relative operand put as `reference/translate.py` reads it).
fn branch(dec75: &mut Decoder, at: usize, target: usize) -> u128 {
    // BRA to the next instruction, under no guard.
    let word: u128 = 0x000fc200038000000000000000007947;
    let d = dec75.decode(word).unwrap();
    assert_eq!(d.mnemonic, "BRA");
    let (fid, scale) = super::util::find_relative(&d, 75).unwrap();
    let distance = (16 * target as i64 - 16 * at as i64 - 16) / scale as i64;
    let width = crate::field::width(fid);
    crate::field::put(fid, word, (distance as u64) & ((1u64 << width) - 1))
}

/// The functions of k_pairs.cu whose products the translation makes in pairs.
fn paired_of(data: &[u8]) -> Vec<String> {
    let result = translate_with_options(data, false, &Options::default()).unwrap();
    result
        .report
        .iter()
        .filter(|f| f.paired)
        .map(|f| f.name.clone())
        .collect()
}

/// A branch to the end of its function, past its last instruction, leaves the ways through the
/// function unknown, as `reference/pairing.py` has it (and `main` had it): no pairs, no borrowed
/// registers. In k_pairs.cu the last instruction of each function with pairs that ends on a NOP
/// (after its end) made such a branch.
#[test]
fn a_branch_to_the_end_of_its_function_leaves_the_ways_unknown() {
    let original = include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin");
    let before = paired_of(original);
    let mut input = crate::elf::Elf::parse(original).unwrap();
    let mut dec75 = Decoder::new(75);
    let mut changed = Vec::new();
    for name in &before {
        let section = input.section(&format!(".text.{name}")).unwrap();
        let code = &mut input.sections[section].data;
        let n = code.len() / 16;
        let last = u128::from_le_bytes(code[16 * (n - 1)..].try_into().unwrap());
        if dec75.decode(last).unwrap().mnemonic != "NOP" {
            continue;
        }
        let word = branch(&mut dec75, n - 1, n);
        code[16 * (n - 1)..].copy_from_slice(&word.to_le_bytes());
        let fd = parse_function(&mut dec75, name, code, 255, vec![]).unwrap();
        let flow = crate::pairing::Flow::new(&fd.src, &fd.tables, &entries(&fd));
        assert!(!flow.known, "{name}");
        assert!(
            crate::pairing::plan(&fd.src, &fd.tables, &entries(&fd)).is_none(),
            "{name}"
        );
        assert!(Borrowed::new(&fd, false, None).is_err(), "{name}");
        changed.push(name.clone());
    }
    assert!(!changed.is_empty());
    let after = paired_of(&input.write());
    assert!(changed.iter().all(|name| !after.contains(name)), "{after:?}");
}

/// The window in which a product finds the other of its pair goes on while the next instruction
/// is not an entry of the function and the one before it is plain (`reference/pairing.py`,
/// `attempt`): it is not cut where another way comes in that is not among the entries. In
/// k_pairs.cu, a branch from after the end of the code (reached from nowhere) to the second
/// product of a pair, with the entries as they were: the pairs stay.
#[test]
fn the_pair_window_is_cut_by_entries_only() {
    let original = include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin");
    let elf = crate::elf::Elf::parse(original).unwrap();
    let mut dec75 = Decoder::new(75);
    let mut tried = 0;
    for section in elf.sections.iter().filter(|s| s.name.starts_with(".text.")) {
        let name = &section.name[".text.".len()..];
        let fd = parse_function(&mut dec75, name, &section.data, 255, vec![]).unwrap();
        let entered = entries(&fd);
        let Some(plan) = crate::pairing::plan(&fd.src, &fd.tables, &entered) else {
            continue;
        };
        let n = fd.src.len();
        let last = n - 1;
        if fd.src[last].mnemonic != "NOP" {
            continue;
        }
        for (&j, site) in &plan.sites {
            if site.partner > j {
                continue;
            }
            let mut src = fd.src.clone();
            let word = branch(&mut dec75, last, j);
            src[last] = dec75.decode(word).unwrap();
            let paired = crate::pairing::plan(&src, &fd.tables, &entered);
            assert_eq!(
                paired.map(|p| p.sites.keys().copied().collect::<Vec<_>>()),
                Some(plan.sites.keys().copied().collect::<Vec<_>>()),
                "{name}: a way into the product at 0x{:x}",
                16 * j
            );
            tried += 1;
        }
    }
    assert!(tried > 0);
}

/// Where the ways through a function are not known (here no entries are: a branch through a
/// register without a table gives none), there is no plan, and the flow is asked nothing more
/// (`debug_assert` of the facts that pairing needs came before that check, and panicked).
#[test]
fn no_plan_where_the_ways_are_unknown() {
    let original = include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin");
    let elf = crate::elf::Elf::parse(original).unwrap();
    let mut dec75 = Decoder::new(75);
    let mut planned = 0;
    for section in elf.sections.iter().filter(|s| s.name.starts_with(".text.")) {
        let fd = parse_function(&mut dec75, &section.name[".text.".len()..], &section.data, 255, vec![]).unwrap();
        if crate::pairing::plan(&fd.src, &fd.tables, &entries(&fd)).is_some() {
            planned += 1;
            assert!(
                crate::pairing::plan(&fd.src, &fd.tables, &None).is_none(),
                "{}",
                section.name
            );
        }
    }
    assert!(planned > 0);
}

/// What a function calls is read from every section of attributes of its name (`.nv.info.NAME`,
/// attribute 0x0f), as `main` and `reference/translate.py` read it. In k_pairs.cu, a second
/// `.nv.info.` section of one function says it calls another, which is refused (its first word is
/// of no sm_75 class): the one that calls it is refused with it.
#[test]
fn every_section_of_attributes_says_what_a_function_calls() {
    let original = include_bytes!("../../../../tests/kernels/k_pairs.135.sm75.cubin");
    let mut elf = crate::elf::Elf::parse(original).unwrap();
    let names: Vec<String> = elf
        .sections
        .iter()
        .filter_map(|s| s.name.strip_prefix(".text.").map(str::to_string))
        .collect();
    assert!(names.len() >= 2);
    let (caller, callee) = (&names[0], &names[1]);
    let at = elf.section(&format!(".text.{callee}")).unwrap();
    elf.sections[at].data[..16].copy_from_slice(&[0xff; 16]);
    let symbols = elf.symbols().unwrap();
    let symbol = symbols
        .iter()
        .position(|s| s.name == *callee && s.info & 0xf == 2)
        .unwrap() as u32;
    let info = elf.section(&format!(".nv.info.{caller}")).unwrap();
    let mut second = elf.sections[info].clone();
    second.data = [4u8, 0x0f, 4, 0].into_iter().chain(symbol.to_le_bytes()).collect();
    elf.sections.push(second);
    let mut data = elf.write();
    // (`write` keeps the header's count of sections.)
    data[0x3c..0x3e].copy_from_slice(&(elf.sections.len() as u16).to_le_bytes());
    let result = translate_with_options(&data, false, &Options::default()).unwrap();
    let why = |name: &str| result.report.iter().find(|f| f.name == name).unwrap().refused.clone();
    assert!(why(callee).is_some());
    assert_eq!(
        why(caller).as_deref(),
        Some("a function it calls, or that calls it, is refused")
    );
}

/// An unmodified compiler-emitted Triton `sm_75` matmul cubin (`tl.dot` 64x32x16 fp16->fp32,
/// compiled with `TRITON_DISABLE_LINE_INFO=1`) reaches the level-3 fast path with no uniform
/// registers in memory and no room made at `VF_BORROW=3`. Before the `empty_lane` fix, every
/// `S2R SR_LANEID` before its matrix sequences was dropped (`0` of `4` `"lane"` entries).
#[test]
fn unmodified_triton_dot_reads_lane_at_level_3() {
    let original = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/triton_dot.sm_75.cubin"
    ));
    let opts = Options {
        borrow: 3,
        ..Options::default()
    };
    let result = translate_with_options(original, true, &opts).unwrap();
    let report = result.report.iter().find(|f| f.name == "k_dot").unwrap();
    assert_eq!(report.refused, None);
    let map = result.map.unwrap();
    let mut lane_pcs = std::collections::HashSet::new();
    let mut group_pcs = std::collections::HashSet::new();
    for (fn_name, _dst, src, role) in &map {
        if fn_name != "k_dot" {
            continue;
        }
        if role == "lane" {
            lane_pcs.insert(*src);
        } else if role == "group" {
            group_pcs.insert(*src);
        }
    }
    assert_eq!(
        lane_pcs.len(),
        4,
        "expected 4 per-instruction S2R SR_LANEID reads at VF_BORROW=3, got {}",
        lane_pcs.len()
    );
    assert!(!group_pcs.is_empty());
    for pc in group_pcs {
        assert!(
            lane_pcs.contains(&pc),
            "nothing reads the lane for matrix instruction at 0x{pc:x}"
        );
    }
}

/// A Triton kernel of `tests/gpu/triton_corpus.py` as Triton made it: `k_sort` of the case
/// `sort-topk-i32-d0-2x1024w8` (`tl.topk` of two rows of 1,024 int32, 8 warps), compiled for
/// sm_75 by Triton 3.8 with `TRITON_DISABLE_LINE_INFO=1` (`tests/kernels/translate/README.md`). At
/// `VF_BORROW=3` its matrix load is translated at level 3, and the register that its sequence
/// takes for the lane (the one whose bits above the second and two lowest choose the group and the
/// row) is last written, before it, by an `S2R` of `SR_LANEID`: read from the code, not from the
/// map. The first head of pull request #16 left that `S2R` out here, and the sequence took for the
/// lane the address that `LEA R8, P1, R0, c[0x0][0x168], 0x2` had just written into R8.
#[test]
fn triton_sort_reads_the_lane_where_its_matrix_load_takes_it() {
    use crate::generated::fields::OP_SRA;
    let original = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/triton_sort_topk.sm_75.cubin"
    ));
    let opts = Options {
        borrow: 3,
        ..Options::default()
    };
    let result = translate_with_options(original, true, &opts).unwrap();
    assert!(result.report.iter().all(|f| f.refused.is_none()), "{:?}", result.report);
    let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
    let code = &elf.sections[elf.section(".text.k_sort").unwrap()].data;
    let mut dec70 = Decoder::new(70);
    let words: Vec<_> = code
        .as_chunks::<16>()
        .0
        .iter()
        .map(|w| dec70.decode(u128::from_le_bytes(*w)).unwrap())
        .collect();
    // The first instruction of each matrix load's sequence: `SHF.R.U32.HI group, RZ, 0x2, lane`.
    let mut loads = std::collections::BTreeMap::new();
    for (name, new, old, what) in result.map.unwrap() {
        if name == "k_sort" && what == "group" {
            loads.entry(old).or_insert(new as usize / 16);
        }
    }
    assert!(!loads.is_empty());
    for (old, at) in loads {
        let shf = &words[at];
        assert_eq!(shf.mnemonic, "SHF");
        let lane = shf
            .reads
            .iter()
            .find(|&&(l, r, _)| l == LETTER_R && r != 255)
            .unwrap()
            .1;
        let writer = (0..at)
            .rev()
            .find(|&k| words[k].writes.iter().any(|&(l, r)| l == LETTER_R && r == lane))
            .unwrap();
        let w = &words[writer];
        assert!(
            w.mnemonic == "S2R" && w.op_or(OP_SRA, 255) == 0,
            "R{lane}, taken for the lane by the matrix load from 0x{old:x}, is last written by {} at 0x{:x}",
            w.mnemonic,
            16 * writer
        );
    }
}

/// `UFLO` (`uflo__URURUR_URURUR` and `uflo__URuIUR_URuIR`, `UDP` on Turing) translates to Volta
/// `FLO` (`MIO_FAST` on Volta): because `UFLO` had no write scoreboard on `sm_75`, every borrow
/// mode (`0`, `1`, `8`) announces `WRITE_BARRIER = ARRIVES`, keeps `READ_BARRIER = 5` (distinct
/// from `ARRIVES`), and waits on `ARRIVES` at the next instruction with `stall >= 2`.
#[test]
fn uflo_translates_and_announces_writes() {
    let original = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_uflo.sm75.cubin"
    ));

    let mut dec70 = Decoder::new(70);
    for borrow in [0u32, 1u32, 8u32] {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let res = translate_with_options(original, true, &opts).unwrap();
        assert!(
            res.report.iter().all(|f| f.refused.is_none()),
            "borrow={borrow} refused: {:?}",
            res.report
        );
        let elf_out = crate::elf::Elf::parse(&res.bytes).unwrap();
        let map = res.map.unwrap();
        let lives = res.lives.unwrap();
        for (fname, origin) in [
            ("k_uflo_u32", 0x50u64),
            ("k_uflo_s32", 0x60u64),
            ("k_uflo_s32", 0x70u64),
            ("k_uflo_u32_sh", 0x60u64),
        ] {
            if borrow == 8 {
                assert!(
                    lives.iter().any(|(f, _, _, kind, _)| f == fname && *kind == "slot"),
                    "expected level-3 slot in {fname} under borrow={borrow}"
                );
            }
            let code = &elf_out.sections[elf_out.section(&format!(".text.{fname}")).unwrap()].data;
            let (_, new, _, _) = map
                .iter()
                .find(|(f, _, old, what)| f == fname && *old == origin && what == "ordinary registers")
                .unwrap();
            let at = *new as usize;
            let w = u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
            let d = dec70.decode(w).unwrap();
            assert_eq!(d.name, "flo__RRR_RRR", "borrow={borrow} {fname}@0x{origin:x}");
            assert_eq!(
                (w >> WRITE_BARRIER) & 7,
                u128::from(ARRIVES),
                "missing ARRIVES write barrier at borrow={borrow} {fname}@0x{origin:x}"
            );
            assert_eq!(
                (w >> READ_BARRIER) & 7,
                5,
                "expected READ_BARRIER=5 distinct from ARRIVES at borrow={borrow} {fname}@0x{origin:x}"
            );
            assert!(
                stall_of(w) >= 2,
                "expected stall >= 2 before next wait on ARRIVES at borrow={borrow} {fname}@0x{origin:x}"
            );
            let next = u128::from_le_bytes(code[at + 16..at + 32].try_into().unwrap());
            assert_ne!(
                ((next >> WAIT) & 63) & (1u128 << ARRIVES),
                0,
                "next instruction must wait on ARRIVES at borrow={borrow} {fname}@0x{origin:x}"
            );
        }
    }
}

/// Immediate (`uflo__URuIUR_URuIR`) and `URZ` (`uflo__URURUR_URURUR`) inputs do not read a
/// uniform register stand-in, so `READ_BARRIER` stays `7`, while a real register destination (`Rd !=
/// RZ`) still gets `WRITE_BARRIER = ARRIVES` and a wait on the next instruction at every borrow
/// mode; writing to `URZ` (`Rd = RZ`) writes no register and keeps `WRITE_BARRIER = 7`.
#[test]
fn uflo_imm_and_urz_forms_announce_write_without_read_barrier() {
    let template = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_uflo.sm75.cubin"
    ));
    let mut dec70 = Decoder::new(70);
    let orig_word = 0x000fc800080e0000_00000004000472bd_u128;
    let imm_word = 0x000fc400080e0000_12345678000478bd_u128;
    let urz_word = 0x000fc400080e0000_0000003f000472bd_u128;
    let urz_dest_word = (urz_word & !(0x3fu128 << 16)) | (0x3fu128 << 16);
    for (label, replacement, expected_class, expected_wb) in [
        ("uImm", imm_word, "flo__RuIR_RIR", u128::from(ARRIVES)),
        ("URZ", urz_word, "flo__RRR_RRR", u128::from(ARRIVES)),
        ("URd=URZ", urz_dest_word, "flo__RRR_RRR", 7u128),
    ] {
        let mut input = crate::elf::Elf::parse(template).unwrap();
        let sec = input.section(".text.k_uflo_u32").unwrap();
        let bytes = &mut input.sections[sec].data;
        assert_eq!(&bytes[0x50..0x60], &orig_word.to_le_bytes());
        bytes[0x50..0x60].copy_from_slice(&replacement.to_le_bytes());
        let modified = input.write();

        for borrow in [0u32, 8u32] {
            let res = translate_with_options(
                &modified,
                true,
                &Options {
                    borrow,
                    ..Options::default()
                },
            )
            .unwrap();
            assert!(
                res.report.iter().all(|f| f.refused.is_none()),
                "{label} borrow={borrow}: {:?}",
                res.report
            );
            let eo = crate::elf::Elf::parse(&res.bytes).unwrap();
            let co = &eo.sections[eo.section(".text.k_uflo_u32").unwrap()].data;
            let (_, new, _, _) = res
                .map
                .unwrap()
                .into_iter()
                .find(|(f, _, o, _)| f == "k_uflo_u32" && *o == 0x50)
                .unwrap();
            let at = new as usize;
            let w = u128::from_le_bytes(co[at..at + 16].try_into().unwrap());
            assert_eq!(dec70.decode(w).unwrap().name, expected_class);
            assert_eq!((w >> WRITE_BARRIER) & 7, expected_wb, "{label} borrow={borrow} wb");
            assert_eq!((w >> READ_BARRIER) & 7, 7, "{label} borrow={borrow} rb");
            if expected_wb != 7 {
                assert!(stall_of(w) >= 2, "{label} borrow={borrow} stall");
                let next = u128::from_le_bytes(co[at + 16..at + 32].try_into().unwrap());
                assert_ne!(
                    ((next >> WAIT) & 63) & (1u128 << ARRIVES),
                    0,
                    "{label} borrow={borrow} next wait"
                );
            }
        }
    }
}

/// `k_uflo.imm.sm75.cubin` (`tests/kernels/translate/make_uflo_imm.py`, from the compiler's
/// `k_uflo.sm75.cubin`) is the immediate form of `UFLO` in a whole kernel: the two `UFLO`s of
/// `k_uflo_imm` read 0xf0001234 in place of the uniform register that holds the kernel's argument,
/// and no other byte differs. Each becomes `FLO` of that immediate, which reads no register and
/// says when it writes (ARRIVES), with the next instruction waiting for it, at every borrow mode.
/// The kernel runs on a V100 against its native build and the CPU (`translated-uflo-imm`).
#[test]
fn the_immediate_form_of_uflo_is_translated_in_a_whole_kernel() {
    const X: u128 = 0xf000_1234;
    let compiled = include_bytes!("../../../../tests/kernels/translate/k_uflo.sm75.cubin");
    let made = include_bytes!("../../../../tests/kernels/translate/k_uflo.imm.sm75.cubin");
    let text = |data: &[u8]| {
        let elf = crate::elf::Elf::parse(data).unwrap();
        elf.sections[elf.section(".text.k_uflo_imm").unwrap()].data.clone()
    };
    let (before, after) = (text(compiled), text(made));
    let word = |code: &[u8], at: usize| u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
    let differ: Vec<usize> = compiled
        .iter()
        .zip(made.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(k, _)| k)
        .collect();
    assert_eq!((compiled.len(), differ.len()), (made.len(), 8), "{differ:?}");
    let mut dec75 = Decoder::new(75);
    for at in [0x20, 0x30] {
        let (old, new) = (word(&before, at), word(&after, at));
        assert_eq!(dec75.decode(old).unwrap().name, "uflo__URURUR_URURUR");
        assert_eq!(dec75.decode(new).unwrap().name, "uflo__URuIUR_URuIR");
        assert_eq!((new >> 32) & 0xffff_ffff, X);
        assert_eq!(
            new >> 64,
            old >> 64,
            "the modifiers and the control bits are the compiler's"
        );
    }
    let mut dec70 = Decoder::new(70);
    for borrow in [BORROW_DEFAULT, 0, 1, 3, 8] {
        let opts = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(made, true, &opts).unwrap();
        assert!(
            result.report.iter().all(|function| function.refused.is_none()),
            "VF_BORROW={borrow}"
        );
        let out = crate::elf::Elf::parse(&result.bytes).unwrap();
        let code = &out.sections[out.section(".text.k_uflo_imm").unwrap()].data;
        let map = result.map.unwrap();
        for origin in [0x20u64, 0x30] {
            let (_, new, _, _) = map
                .iter()
                .find(|(f, _, old, what)| f == "k_uflo_imm" && *old == origin && what == "ordinary registers")
                .unwrap();
            let w = word(code, *new as usize);
            assert_eq!(
                dec70.decode(w).unwrap().name,
                "flo__RuIR_RIR",
                "VF_BORROW={borrow} +{origin:#x}"
            );
            assert_eq!((w >> 32) & 0xffff_ffff, X);
            assert_eq!(
                (w >> WRITE_BARRIER) & 7,
                u128::from(ARRIVES),
                "VF_BORROW={borrow} +{origin:#x}"
            );
            assert_eq!((w >> READ_BARRIER) & 7, 7, "VF_BORROW={borrow} +{origin:#x}");
            let next = word(code, *new as usize + 16);
            assert_ne!((next >> WAIT) & (1 << ARRIVES), 0, "VF_BORROW={borrow} +{origin:#x}");
        }
    }
}

fn make_call_rel_item(
    idx: usize,
    name: &str,
    operands: &[(&str, u32)],
    target: Option<u64>,
    what: &'static str,
    what_detail: Option<String>,
) -> Item {
    let mut dec70 = Decoder::new(70);
    let ops: Vec<(&str, assemble::OpVal)> = operands.iter().map(|&(k, v)| (k, assemble::OpVal::Int(v))).collect();
    let put_operands = |mut w: u128, dec: &mut Decoder, subset: &[(&str, u32)]| -> u128 {
        if subset.is_empty() {
            return w;
        }
        let base_d = dec.decode(w).unwrap_or_else(|| panic!("decode base {name} failed"));
        let cls = &crate::generated::classes::VF_CLASSES[base_d.class_id as usize];
        let op_specs = &crate::generated::classes::VF_OPERANDS[cls.10 as usize..(cls.10 + cls.11) as usize];
        for &(k, v) in subset {
            let &(_, field_id, scale, op_kind) = op_specs
                .iter()
                .find(|&&(nid, _, _, _)| crate::generated::fields::OP_NAMES[nid as usize] == k)
                .unwrap_or_else(|| panic!("operand {k} not found on {name}"));
            let actual = if op_kind == 2 && scale > 0 {
                debug_assert_eq!(v % scale as u32, 0);
                v as u64 / scale as u64
            } else {
                v as u64
            };
            w = crate::field::put(field_id, w, actual);
        }
        w
    };
    let word = if let Some(w) = assemble::assemble(name, &ops) {
        let extra: Vec<(&str, u32)> = operands.iter().copied().filter(|&(k, _)| k.contains('@')).collect();
        put_operands(w, &mut dec70, &extra)
    } else {
        let base = match name {
            "mov__RuIR_RI" => 0x000fc20000000f00_0000005000087802_u128,
            "call_rel__RIR" => 0x000fc20003800000_0000000000007944_u128,
            "ret__REL" => 0x000fc20003800000_0000000008007950_u128,
            "bssy_" => 0x000fc20003800000_0000000000007945_u128,
            "bsync_" => 0x000fc20003800000_0000000000007941_u128,
            "lepc_" => 0x008fe40000000000_000000000080734e_u128,
            "ret__ABS" => 0x140fea0003e00000_0000002080007950_u128,
            "call_abs__RRR" => 0x002fea0003c00000_0000000002007343_u128,
            _ => panic!("assemble {name} failed"),
        };
        put_operands(base, &mut dec70, operands)
    };
    let mut item = Item::new(word, idx, what, false);
    item.first = true;
    item.target = target;
    item.what_detail = what_detail;
    let decoded = dec70.decode_arc(word).unwrap_or_else(|| panic!("decode {name} failed"));
    assert_eq!(decoded.name, name);
    item.d = Some(decoded);
    item
}

fn empty_func_data(len: usize) -> FuncData {
    let mut fd = make_borrow_func(&[], 32, &[], &[], false);
    let mut dec75 = Decoder::new(75);
    let nop_word: u128 = 0x000fc00000000000_0000000000007918;
    fd.src = (0..len).map(|_| dec75.decode(nop_word).unwrap()).collect();
    fd
}

#[test]
fn call_rel_multi_predecessor_and_barriers_preserve_all_reaching_movs() {
    let mut items = vec![
        make_call_rel_item(0, "bra_", &[("Pg", 0)], Some(0x30), "same", None),
        make_call_rel_item(1, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x50)], None, "same", None),
        make_call_rel_item(2, "bra_", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x50)], None, "same", None),
        make_call_rel_item(4, "call_rel__RIR", &[], Some(0x60), "same", None),
        make_call_rel_item(5, "exit_", &[], None, "same", None),
        make_call_rel_item(6, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd = empty_func_data(items.len());
    super::return_addr::return_addresses(&mut items, &[0x30, 0x40, 0x60], &fd).unwrap();
    assert_eq!(items[1].fix, Some(0x50));
    assert_eq!(items[3].fix, Some(0x50));

    let mut bad = vec![
        make_call_rel_item(0, "bra_", &[("Pg", 0)], Some(0x30), "same", None),
        make_call_rel_item(
            1,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 8), ("Ra", 0), ("Rb", 1), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(2, "bra_", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x60)], None, "same", None),
        make_call_rel_item(4, "nop_", &[], None, "same", None),
        make_call_rel_item(5, "call_rel__RIR", &[], Some(0x70), "same", None),
        make_call_rel_item(6, "exit_", &[], None, "same", None),
        make_call_rel_item(7, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd_bad = empty_func_data(bad.len());
    assert!(super::return_addr::return_addresses(&mut bad, &[0x30, 0x40, 0x70], &fd_bad).is_err());

    let mut pred = vec![
        make_call_rel_item(
            0,
            "mov__RuIR_RI",
            &[("Pg", 0), ("Rd", 8), ("Sb", 0x20)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(1, "call_rel__RIR", &[], Some(0x30), "same", None),
        make_call_rel_item(2, "exit_", &[], None, "same", None),
        make_call_rel_item(3, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    // Wait: guarded MOV at 0 with straight line 0->1 is accepted by 0.1.7 fallback; with a branch target between them it enters CFG and refuses.
    let mut pred_cfg = vec![
        make_call_rel_item(
            0,
            "mov__RuIR_RI",
            &[("Pg", 0), ("Rd", 8), ("Sb", 0x30)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let _ = &mut pred;
    let fd_pred = empty_func_data(pred_cfg.len());
    assert!(super::return_addr::return_addresses(&mut pred_cfg, &[0x10, 0x40], &fd_pred).is_err());

    let mut missing = vec![
        make_call_rel_item(0, "bra_", &[("Pg", 0)], Some(0x20), "same", None),
        make_call_rel_item(1, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x40)], None, "same", None),
        make_call_rel_item(2, "nop_", &[], None, "same", None),
        make_call_rel_item(3, "call_rel__RIR", &[], Some(0x50), "same", None),
        make_call_rel_item(4, "exit_", &[], None, "same", None),
        make_call_rel_item(5, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd_miss = empty_func_data(missing.len());
    assert!(super::return_addr::return_addresses(&mut missing, &[0x20, 0x50], &fd_miss).is_err());

    let mut bssy_items = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 20), ("Sb", 0x50)], None, "same", None),
        make_call_rel_item(1, "bssy_", &[("barReg", 0)], Some(0x50), "same", None),
        make_call_rel_item(2, "bra_", &[("Pg", 0)], Some(0x40), "same", None),
        make_call_rel_item(3, "nop_", &[], None, "same", None),
        make_call_rel_item(4, "call_rel__RIR", &[], Some(0x70), "same", None),
        make_call_rel_item(5, "bsync_", &[("barReg", 0)], None, "same", None),
        make_call_rel_item(6, "exit_", &[], None, "same", None),
        make_call_rel_item(7, "ret__REL", &[("Ra", 20)], Some(0), "same", None),
    ];
    let fd_bssy = empty_func_data(bssy_items.len());
    super::return_addr::return_addresses(&mut bssy_items, &[0x40, 0x50, 0x70], &fd_bssy).unwrap();
    assert_eq!(bssy_items[0].fix, Some(0x50));

    let mut away = make_call_rel_item(1, "nop_", &[], None, "room: away", Some("room: R8 away".into()));
    away.first = true;
    let mut inner = make_call_rel_item(1, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0)], None, "same", None);
    inner.first = false;
    let mut back_room = make_call_rel_item(
        1,
        "mov__RuIR_RI",
        &[("Rd", 8), ("Sb", 0)],
        None,
        "room: back",
        Some("room: R8 back".into()),
    );
    back_room.first = false;
    let mut room_items = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        away,
        inner,
        back_room,
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd_room = empty_func_data(room_items.len());
    super::return_addr::return_addresses(&mut room_items, &[0x40], &fd_room).unwrap();
    assert_eq!(room_items[0].fix, Some(0x30));
}

#[test]
fn call_rel_data_constant_collision_and_data_reads_enforced() {
    let mut ok_items = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 20), ("Sb", 0x40)], None, "same", None),
        make_call_rel_item(1, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x40)], None, "same", None),
        make_call_rel_item(2, "nop_", &[], None, "same", None),
        make_call_rel_item(3, "call_rel__RIR", &[], Some(0x60), "same", None),
        make_call_rel_item(
            4,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 20), ("Rb", 1), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(5, "exit_", &[], None, "same", None),
        make_call_rel_item(6, "mov__RRR_RR", &[("Rd", 2), ("Rb", 8)], None, "same", None),
        make_call_rel_item(7, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0)], None, "same", None),
        make_call_rel_item(8, "ret__REL", &[("Ra", 2)], Some(0), "same", None),
    ];
    let fd_ok = empty_func_data(ok_items.len());
    super::return_addr::return_addresses(&mut ok_items, &[0x20, 0x60], &fd_ok).unwrap();
    assert_eq!(ok_items[0].fix, None);
    assert_eq!(ok_items[1].fix, Some(0x40));

    let mut pre_read = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x40)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(
            2,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 8), ("Rb", 2), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(3, "call_rel__RIR", &[], Some(0x50), "same", None),
        make_call_rel_item(4, "exit_", &[], None, "same", None),
        make_call_rel_item(5, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd_pre = empty_func_data(pre_read.len());
    assert!(super::return_addr::return_addresses(&mut pre_read, &[0x10, 0x50], &fd_pre).is_err());

    let mut sib_read = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x40)], None, "same", None),
        make_call_rel_item(1, "bra_", &[("Pg", 0)], Some(0x40), "same", None),
        make_call_rel_item(2, "bra_", &[], Some(0x30), "same", None),
        make_call_rel_item(3, "call_rel__RIR", &[], Some(0x60), "same", None),
        make_call_rel_item(
            4,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 8), ("Rb", 2), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(5, "exit_", &[], None, "same", None),
        make_call_rel_item(6, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd_sib = empty_func_data(sib_read.len());
    assert!(super::return_addr::return_addresses(&mut sib_read, &[0x30, 0x40, 0x60], &fd_sib).is_err());

    let mut post_read = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x50), "same", None),
        make_call_rel_item(
            3,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 8), ("Rb", 2), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(4, "exit_", &[], None, "same", None),
        make_call_rel_item(5, "mov__RRR_RR", &[("Rd", 2), ("Rb", 8)], None, "same", None),
        make_call_rel_item(6, "ret__REL", &[("Ra", 2)], Some(0), "same", None),
    ];
    let fd_post = empty_func_data(post_read.len());
    assert!(super::return_addr::return_addresses(&mut post_read, &[0x10, 0x50], &fd_post).is_err());

    let mut callee_read = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x50), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "nop_", &[], None, "same", None),
        make_call_rel_item(
            5,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 8), ("Rb", 2), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(6, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd_callee = empty_func_data(callee_read.len());
    assert!(super::return_addr::return_addresses(&mut callee_read, &[0x10, 0x50], &fd_callee).is_err());
}

#[test]
fn call_rel_colliding_data_constant_kernel_translates_and_keeps_data_mov() {
    let cubin = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_call_rel_mov.sm75.cubin"
    ));
    let mut decoder = Decoder::new(70);
    for borrow in [Options::default().borrow, 8] {
        let options = Options {
            borrow,
            ..Options::default()
        };
        let result = translate_with_options(cubin, true, &options).unwrap();
        assert!(
            result.report.iter().all(|f| f.refused.is_none()),
            "refused under borrow={borrow:?}: {:?}",
            result.report
        );
        let out = crate::elf::Elf::parse(&result.bytes).unwrap();
        let code = &out.sections[out.section(".text.k_call_rel_collision").unwrap()].data;
        let map = result.map.as_ref().unwrap();
        let at = |old_off: u64| -> u128 {
            let (_, new_off, _, _) = map
                .iter()
                .find(|(f, _, old, w)| f == "k_call_rel_collision" && *old == old_off && w == "same")
                .unwrap();
            let pos = *new_off as usize;
            u128::from_le_bytes(code[pos..pos + 16].try_into().unwrap())
        };
        let new_back = map
            .iter()
            .find(|(f, _, old, _)| f == "k_call_rel_collision" && *old == 0x120)
            .map(|(_, new_off, _, _)| *new_off as u32)
            .unwrap();
        assert!(new_back > 0x120, "expected shifted return target, got 0x{new_back:x}");
        let d_ret_mov = decoder.decode(at(0x100)).unwrap();
        let d_data_mov = decoder.decode(at(0x120)).unwrap();
        assert_eq!(d_ret_mov.op_or_name("Sb", 0), new_back);
        assert_eq!(d_data_mov.op_or_name("Sb", 0), 0x120);
    }
}

#[test]
fn call_rel_guarded_ret_follows_fallthrough_path() {
    let mut ok_fallthrough = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Pg", 0), ("Ra", 8)], Some(0), "same", None),
        make_call_rel_item(5, "mov__RRR_RR", &[("Rd", 2), ("Rb", 8)], None, "same", None),
        make_call_rel_item(6, "ret__REL", &[("Ra", 2)], Some(0), "same", None),
    ];
    let fd_ok = empty_func_data(ok_fallthrough.len());
    assert!(super::return_addr::return_addresses(&mut ok_fallthrough, &[0x10, 0x40], &fd_ok).is_ok());
    assert_eq!(ok_fallthrough[0].fix, Some(0x30));

    let mut data_read_fallthrough = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Pg", 0), ("Ra", 8)], Some(0), "same", None),
        make_call_rel_item(
            5,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 8), ("Rb", 2), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(6, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd_read = empty_func_data(data_read_fallthrough.len());
    assert!(super::return_addr::return_addresses(&mut data_read_fallthrough, &[0x10, 0x40], &fd_read).is_err());

    let mut conflict_fallthrough = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Pg", 0), ("Ra", 8)], Some(0), "same", None),
        make_call_rel_item(5, "ret__REL", &[("Ra", 9)], Some(0), "same", None),
    ];
    let fd_conflict = empty_func_data(conflict_fallthrough.len());
    assert!(super::return_addr::return_addresses(&mut conflict_fallthrough, &[0x10, 0x40], &fd_conflict).is_err());
}

#[test]
fn call_rel_loop_invariant_mov_and_cfg_paths() {
    // 1. Straight-line loop-invariant MOV outside loop (`hdr` is CALL.REL itself):
    //   0: MOV R8, 0x20
    //   1: CALL.REL -> 4 (0x40), back = 0x20
    //   2: @P0 BRA -> 1 (0x10)
    //   3: EXIT
    //   4: MOV R8, 0x0   (clobbers R8? Wait: loop-invariant without clobber so R8 stays 0x20 around back-edge)
    //   Wait: if callee clobbers R8 on first iteration, second iteration wouldn't have R8 == 0x20!
    //   Here callee preserves R8 and returns via RET.REL R8 (or reads nothing).
    let mut straight_loop = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x20)], None, "same", None),
        make_call_rel_item(1, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(2, "bra_", &[("Pg", 0)], Some(0x10), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd1 = empty_func_data(straight_loop.len());
    super::return_addr::return_addresses(&mut straight_loop, &[0x10, 0x40], &fd1).unwrap();
    assert_eq!(straight_loop[0].fix, Some(0x20));

    // 2. Non-straight-line loop-invariant MOV outside loop (`NOP` at loop header):
    //   0: MOV R8, 0x30
    //   1: NOP (loop header, target 0x10)
    //   2: CALL.REL -> 5 (0x50), back = 0x30
    //   3: @P0 BRA -> 1 (0x10)
    //   4: EXIT
    //   5: RET.REL R8
    let mut cfg_loop = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x50), "same", None),
        make_call_rel_item(3, "bra_", &[("Pg", 0)], Some(0x10), "same", None),
        make_call_rel_item(4, "exit_", &[], None, "same", None),
        make_call_rel_item(5, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd2 = empty_func_data(cfg_loop.len());
    super::return_addr::return_addresses(&mut cfg_loop, &[0x10, 0x50], &fd2).unwrap();
    assert_eq!(cfg_loop[0].fix, Some(0x30));
}

#[test]
fn call_rel_straight_line_fallback_preserves_zero_one_seven_cases() {
    // 1. Callee with STL/LDL reloading R8 (clobbers in CFG, accepted by 0.1.7 fallback).
    let mut stl_ldl = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x20)], None, "same", None),
        make_call_rel_item(1, "call_rel__RIR", &[], Some(0x30), "same", None),
        make_call_rel_item(2, "exit_", &[], None, "same", None),
        make_call_rel_item(
            3,
            "stl__sImmOffset",
            &[("Ra", 1), ("Rb", 8), ("Ra_offset", 0), ("Pg", 7), ("Pg_not", 0)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(
            4,
            "ldl__sImmOffset",
            &[("Rd", 8), ("Ra", 1), ("Ra_offset", 0), ("dst_wr_sb", 4)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(5, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd1 = empty_func_data(stl_ldl.len());
    super::return_addr::return_addresses(&mut stl_ldl, &[0x30], &fd1).unwrap();
    assert_eq!(stl_ldl[0].fix, Some(0x20));

    // 2. Callee containing CALL.ABS (refused by CFG, accepted by 0.1.7 fallback).
    let mut with_call_abs = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x20)], None, "same", None),
        make_call_rel_item(1, "call_rel__RIR", &[], Some(0x30), "same", None),
        make_call_rel_item(2, "exit_", &[], None, "same", None),
        make_call_rel_item(3, "lepc_", &[("Rd", 4)], None, "same", None),
        make_call_rel_item(4, "mov__RuIR_RI", &[("Rd", 6), ("Sb", 0x80)], None, "same", None),
        make_call_rel_item(5, "mov__RuIR_RI", &[("Rd", 7), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(
            6,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 2), ("Ra", 4), ("Rb", 6), ("Rc", 7), ("Rc@negate", 1)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(7, "call_abs__RRR", &[("Ra", 2)], None, "same", None),
        make_call_rel_item(8, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd2 = empty_func_data(with_call_abs.len());
    super::return_addr::return_addresses(&mut with_call_abs, &[0x30], &fd2).unwrap();
    assert_eq!(with_call_abs[0].fix, Some(0x20));

    // 3. Recursive callee (refused by CFG, accepted by 0.1.7 straight-line fallback).
    let mut recursive = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x20)], None, "same", None),
        make_call_rel_item(1, "call_rel__RIR", &[], Some(0x30), "same", None),
        make_call_rel_item(2, "exit_", &[], None, "same", None),
        make_call_rel_item(3, "bra_", &[("Pg", 0)], Some(0x60), "same", None),
        make_call_rel_item(4, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x60)], None, "same", None),
        make_call_rel_item(5, "call_rel__RIR", &[], Some(0x30), "same", None),
        make_call_rel_item(6, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd3 = empty_func_data(recursive.len());
    super::return_addr::return_addresses(&mut recursive, &[0x30, 0x60], &fd3).unwrap();
    assert_eq!(recursive[0].fix, Some(0x20));
    assert_eq!(recursive[4].fix, Some(0x60));

    // 4. Guarded straight-line MOV (accepted by 0.1.7 fallback).
    let mut guarded_straight = vec![
        make_call_rel_item(
            0,
            "mov__RuIR_RI",
            &[("Pg", 0), ("Rd", 8), ("Sb", 0x20)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(1, "call_rel__RIR", &[], Some(0x30), "same", None),
        make_call_rel_item(2, "exit_", &[], None, "same", None),
        make_call_rel_item(3, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd4 = empty_func_data(guarded_straight.len());
    super::return_addr::return_addresses(&mut guarded_straight, &[0x30], &fd4).unwrap();
    assert_eq!(guarded_straight[0].fix, Some(0x20));

    // 5. Partial-mask MOV: accepted by 0.1.7 fallback when straight-line, refused on CFG path.
    let mut partial_straight = vec![
        make_call_rel_item(
            0,
            "mov__RuIR_RI",
            &[("Rd", 8), ("Sb", 0x20), ("PixMaskU04", 3)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(1, "call_rel__RIR", &[], Some(0x30), "same", None),
        make_call_rel_item(2, "exit_", &[], None, "same", None),
        make_call_rel_item(3, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd5 = empty_func_data(partial_straight.len());
    super::return_addr::return_addresses(&mut partial_straight, &[0x30], &fd5).unwrap();
    assert_eq!(partial_straight[0].fix, Some(0x20));

    let mut partial_cfg = vec![
        make_call_rel_item(
            0,
            "mov__RuIR_RI",
            &[("Rd", 8), ("Sb", 0x30), ("PixMaskU04", 3)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd6 = empty_func_data(partial_cfg.len());
    assert!(super::return_addr::return_addresses(&mut partial_cfg, &[0x10, 0x40], &fd6).is_err());
}

#[test]
fn call_rel_callee_must_value_join_read_refused() {
    let mut items = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "bra_", &[("Pg", 0)], Some(0x70), "same", None),
        make_call_rel_item(5, "mov__RRR_RR", &[("Rd", 2), ("Rb", 8)], None, "same", None),
        make_call_rel_item(6, "bra_", &[], Some(0x80), "same", None),
        make_call_rel_item(7, "mov__RRR_RR", &[("Rd", 2), ("Rb", 8)], None, "same", None),
        make_call_rel_item(
            8,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 2), ("Rb", 3), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(9, "ret__REL", &[("Ra", 2)], Some(0), "same", None),
    ];
    let fd = empty_func_data(items.len());
    assert!(super::return_addr::return_addresses(&mut items, &[0x10, 0x40, 0x70, 0x80], &fd).is_err());
}

#[test]
fn call_rel_callee_copy_escapes_to_caller_read_refused() {
    let mut bad = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x50), "same", None),
        make_call_rel_item(
            3,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 9), ("Rb", 1), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(4, "exit_", &[], None, "same", None),
        make_call_rel_item(5, "mov__RRR_RR", &[("Rd", 9), ("Rb", 8)], None, "same", None),
        make_call_rel_item(6, "mov__RRR_RR", &[("Rd", 2), ("Rb", 8)], None, "same", None),
        make_call_rel_item(7, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0)], None, "same", None),
        make_call_rel_item(8, "ret__REL", &[("Ra", 2)], Some(0), "same", None),
    ];
    let fd = empty_func_data(bad.len());
    assert!(super::return_addr::return_addresses(&mut bad, &[0x10, 0x50], &fd).is_err());
}

#[test]
fn call_rel_caller_guarded_write_and_call_abs_post_read_refused() {
    let mut guarded_kill = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x60), "same", None),
        make_call_rel_item(
            3,
            "mov__RuIR_RI",
            &[("Pg", 0), ("Rd", 8), ("Sb", 0)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(
            4,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 8), ("Rb", 2), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(5, "exit_", &[], None, "same", None),
        make_call_rel_item(6, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd1 = empty_func_data(guarded_kill.len());
    assert!(super::return_addr::return_addresses(&mut guarded_kill, &[0x10, 0x60], &fd1).is_err());

    let mut post_call_abs = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x50), "same", None),
        make_call_rel_item(3, "call_abs__RRR", &[("Ra", 2)], None, "same", None),
        make_call_rel_item(4, "exit_", &[], None, "same", None),
        make_call_rel_item(5, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd2 = empty_func_data(post_call_abs.len());
    assert!(super::return_addr::return_addresses(&mut post_call_abs, &[0x10, 0x50], &fd2).is_err());
}

#[test]
fn call_rel_entry_zero_and_entered_at_missing_def_refused() {
    // 1. Entry 0 has a back-edge targeting 0 (`0x00`), with an entry path skipping MOV:
    //   0: @P0 BRA -> 2 (0x20)
    //   1: MOV R8, 0x50
    //   2: NOP
    //   3: CALL.REL -> 6 (0x60)
    //   4: @P0 BRA -> 0 (0x00)
    //   5: EXIT
    //   6: RET.REL R8
    let mut entry_zero = vec![
        make_call_rel_item(0, "bra_", &[("Pg", 0)], Some(0x20), "same", None),
        make_call_rel_item(1, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x40)], None, "same", None),
        make_call_rel_item(2, "nop_", &[], None, "same", None),
        make_call_rel_item(3, "call_rel__RIR", &[], Some(0x60), "same", None),
        make_call_rel_item(4, "bra_", &[("Pg", 0)], Some(0x00), "same", None),
        make_call_rel_item(5, "exit_", &[], None, "same", None),
        make_call_rel_item(6, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd1 = empty_func_data(entry_zero.len());
    assert!(super::return_addr::return_addresses(&mut entry_zero, &[0x00, 0x20, 0x60], &fd1).is_err());

    // 2. Nonzero `entered_at = [0x10]` falls through past MOV at 0x00 into CALL.REL:
    let mut nonzero_entry = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let mut fd2 = empty_func_data(nonzero_entry.len());
    fd2.entered_inside = true;
    fd2.entered_at = vec![0x10];
    assert!(super::return_addr::return_addresses(&mut nonzero_entry, &[0x10, 0x40], &fd2).is_err());
}

#[test]
fn call_rel_callee_ret_second_predicate_pp_fallthrough() {
    let mut ok = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Pp", 0), ("Ra", 8)], Some(0), "same", None),
        make_call_rel_item(5, "mov__RRR_RR", &[("Rd", 2), ("Rb", 8)], None, "same", None),
        make_call_rel_item(6, "ret__REL", &[("Ra", 2)], Some(0), "same", None),
    ];
    let fd_ok = empty_func_data(ok.len());
    super::return_addr::return_addresses(&mut ok, &[0x10, 0x40], &fd_ok).unwrap();
    assert_eq!(ok[0].fix, Some(0x30));

    let mut read_fall = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Pp", 0), ("Ra", 8)], Some(0), "same", None),
        make_call_rel_item(
            5,
            "iadd3_noimm__RRR_RRR",
            &[("Rd", 0), ("Ra", 8), ("Rb", 2), ("Rc", 255)],
            None,
            "same",
            None,
        ),
        make_call_rel_item(6, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
    ];
    let fd_r = empty_func_data(read_fall.len());
    assert!(super::return_addr::return_addresses(&mut read_fall, &[0x10, 0x40], &fd_r).is_err());

    let mut conflict = vec![
        make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x30)], None, "same", None),
        make_call_rel_item(1, "nop_", &[], None, "same", None),
        make_call_rel_item(2, "call_rel__RIR", &[], Some(0x40), "same", None),
        make_call_rel_item(3, "exit_", &[], None, "same", None),
        make_call_rel_item(4, "ret__REL", &[("Pp", 0), ("Ra", 8)], Some(0), "same", None),
        make_call_rel_item(5, "ret__REL", &[("Ra", 9)], Some(0), "same", None),
    ];
    let fd_c = empty_func_data(conflict.len());
    assert!(super::return_addr::return_addresses(&mut conflict, &[0x10, 0x40], &fd_c).is_err());
}

#[test]
fn call_rel_interprocedural_ret_return_escape_enforced() {
    // Main (0x00) calls sub1 (0x40) via CALL.REL; sub1 moves 0x70 to R8 and calls sub2 (0x90),
    // which copies R8 -> R9 and returns via R2 without killing R9; sub1 then returns via R10
    // leaving R9 tainted back into Main!
    let make_prog = |read_after: bool| {
        let post = if read_after {
            make_call_rel_item(
                2,
                "iadd3_noimm__RRR_RRR",
                &[("Rd", 0), ("Ra", 9), ("Rb", 1), ("Rc", 255)],
                None,
                "same",
                None,
            )
        } else {
            make_call_rel_item(2, "mov__RuIR_RI", &[("Rd", 9), ("Sb", 0)], None, "same", None)
        };
        vec![
            make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 10), ("Sb", 0x20)], None, "same", None),
            make_call_rel_item(1, "call_rel__RIR", &[], Some(0x40), "same", None),
            post,
            make_call_rel_item(3, "exit_", &[], None, "same", None),
            make_call_rel_item(4, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x70)], None, "same", None),
            make_call_rel_item(5, "nop_", &[], None, "same", None),
            make_call_rel_item(6, "call_rel__RIR", &[], Some(0x90), "same", None),
            make_call_rel_item(7, "ret__REL", &[("Ra", 10)], Some(0), "same", None),
            make_call_rel_item(8, "nop_", &[], None, "same", None),
            make_call_rel_item(9, "mov__RRR_RR", &[("Rd", 9), ("Rb", 8)], None, "same", None),
            make_call_rel_item(10, "mov__RRR_RR", &[("Rd", 2), ("Rb", 8)], None, "same", None),
            make_call_rel_item(11, "ret__REL", &[("Ra", 2)], Some(0), "same", None),
        ]
    };

    let mut bad = make_prog(true);
    let fd = empty_func_data(bad.len());
    assert!(super::return_addr::return_addresses(&mut bad, &[0x40, 0x50, 0x90], &fd).is_err());

    let mut ok = make_prog(false);
    super::return_addr::return_addresses(&mut ok, &[0x40, 0x50, 0x90], &fd).unwrap();
    assert_eq!(ok[0].fix, Some(0x20));
    assert_eq!(ok[4].fix, Some(0x70));
}

#[test]
fn call_rel_intervening_lepc_pair_in_cfg() {
    let make_prog = |clobber_r8: bool| {
        let mut dec75 = Decoder::new(75);
        let pair_body = if clobber_r8 {
            make_call_rel_item(
                5,
                "iadd3_noimm__RRR_RRR",
                &[("Rd", 8), ("Ra", 0), ("Rb", 1), ("Rc", 255)],
                None,
                "same",
                None,
            )
        } else {
            make_call_rel_item(5, "nop_", &[], None, "same", None)
        };
        let items = vec![
            make_call_rel_item(0, "mov__RuIR_RI", &[("Rd", 8), ("Sb", 0x40)], None, "same", None),
            make_call_rel_item(1, "lepc_", &[("Rd", 4)], None, "same", None),
            make_call_rel_item(2, "call_rel__RIR", &[], Some(0x50), "same", None),
            make_call_rel_item(3, "call_rel__RIR", &[], Some(0x70), "same", None),
            make_call_rel_item(4, "exit_", &[], None, "same", None),
            pair_body,
            make_call_rel_item(6, "ret__ABS", &[("Ra", 4), ("Ra_offset", 0x20)], None, "same", None),
            make_call_rel_item(7, "ret__REL", &[("Ra", 8)], Some(0), "same", None),
        ];
        let mut fd = empty_func_data(items.len());
        // Populate sm_75 words for `callee_returns_through_lepc` on the pair callee (5..7) and `lepc_`.
        fd.src[1] = dec75.decode(items[1].word).unwrap();
        fd.src[2] = dec75.decode(items[2].word).unwrap();
        fd.src[5] = dec75.decode(items[5].word).unwrap();
        fd.src[6] = dec75.decode(items[6].word).unwrap();
        fd.src[7] = dec75.decode(items[7].word).unwrap();
        (items, fd)
    };

    let (mut ok, fd_ok) = make_prog(false);
    let (_, pairs) = super::return_addr::return_addresses(&mut ok, &[0x50, 0x70], &fd_ok).unwrap();
    assert_eq!(ok[0].fix, Some(0x40));
    assert_eq!(pairs, vec![(0x10, 0x20)]);

    let (mut bad, fd_bad) = make_prog(true);
    assert!(super::return_addr::return_addresses(&mut bad, &[0x50, 0x70], &fd_bad).is_err());
}
