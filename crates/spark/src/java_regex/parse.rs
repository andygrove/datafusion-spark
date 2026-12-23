// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Parser for Java's regex syntax.
//!
//! The rules here were found by testing JDK 17's `java.util.regex` as a black box, see
//! `tests/java_regex`. No JDK source code was consulted, as its license is incompatible.

use std::collections::HashMap;
use std::sync::LazyLock;

use crate::java_regex::Error;
use crate::java_regex::ast::{Assertion, Look, Node};
use crate::java_regex::charset::CharSet;
use crate::java_regex::{property, tables};

type Result<T> = std::result::Result<T, Error>;

/// How deeply groups and classes may nest. Java allows more, but fancy-regex doesn't.
const MAX_DEPTH: usize = 64;

const CASE_INSENSITIVE: u32 = 1;
const MULTILINE: u32 = 1 << 1;
const DOTALL: u32 = 1 << 2;
const UNICODE_CASE: u32 = 1 << 3;
const COMMENTS: u32 = 1 << 4;
const UNIX_LINES: u32 = 1 << 5;
const UNICODE_CHARACTER_CLASS: u32 = 1 << 6;

/// A parsed pattern.
pub(crate) struct Parsed {
    pub(crate) node: Node,
    /// The number of capturing groups.
    pub(crate) groups: usize,
    pub(crate) group_names: HashMap<String, usize>,
    /// How case-insensitive backreferences compare characters, if there are any.
    pub(crate) backref_case: Option<BackrefCase>,
}

/// The case-insensitive comparison for backreferences: ASCII only, or Unicode with the `u`
/// or `U` flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackrefCase {
    Ascii,
    Unicode,
}

/// Parses `re` with Java's syntax.
pub(crate) fn parse(re: &str) -> Result<Parsed> {
    let mut p = Parser {
        re,
        flags: 0,
        groups: 0,
        group_names: HashMap::new(),
        backref_case: None,
        unbounded_repeats: 0,
        branches_and_repeats: 0,
    };
    let (ix, node) = p.parse_alt(0, 0)?;
    if ix < re.len() {
        // parse_alt only stops early at a `)`
        return Err(error(ix, "Unmatched closing ')'"));
    }
    let groups = p.groups;
    let mut node = node;
    resolve_backrefs(&mut node, groups);
    Ok(Parsed {
        node,
        groups,
        group_names: p.group_names,
        backref_case: p.backref_case,
    })
}

fn error(index: usize, description: &str) -> Error {
    Error::Syntax {
        description: description.to_string(),
        index,
    }
}

fn unsupported(feature: &str) -> Error {
    Error::Unsupported(feature.to_string())
}

fn too_deep() -> Error {
    unsupported("a pattern nested this deeply")
}

/// A node that never matches.
fn never() -> Node {
    Node::Class(CharSet::new())
}

/// A backreference to a group that doesn't exist compiles in Java but never matches.
fn resolve_backrefs(node: &mut Node, groups: usize) {
    match node {
        Node::Backref { group, .. } if *group > groups => *node = never(),
        Node::Concat(nodes) | Node::Alt(nodes) => {
            for node in nodes {
                resolve_backrefs(node, groups);
            }
        }
        Node::Group(node)
        | Node::Look(_, node)
        | Node::Atomic(node)
        | Node::Repeat { node, .. } => resolve_backrefs(node, groups),
        _ => {}
    }
}

/// What Java works out about the length of a pattern, which decides whether a lookbehind
/// has "an obvious maximum length", and whether a repeat backtracks into its body.
///
/// The rules were found by testing. Java adds up the maximum length in 32-bit arithmetic
/// that wraps around, and only a repeat of a group checks it for overflow. So `(?:abc)*`,
/// with a maximum of `3 * i32::MAX`, has an obvious maximum length and `(?:ab)*` doesn't.
#[derive(Debug, Clone, Copy)]
struct Lengths {
    /// The maximum length.
    total: i32,
    /// The maximum length since the last alternation or optional group, as Java checks what
    /// follows those on its own.
    max: i32,
    /// Whether the maximum length is known.
    valid: bool,
    /// Whether the pattern always matches the same number of characters, as far as Java can
    /// tell. Java counts `\R` as fixed, though it matches one or two characters.
    fixed: bool,
}

impl Lengths {
    fn of(node: &Node) -> Self {
        let mut lengths = Lengths {
            total: 0,
            max: 0,
            valid: true,
            fixed: true,
        };
        lengths.add(node);
        lengths
    }

    fn add_length(&mut self, length: i32) {
        self.total = self.total.wrapping_add(length);
        self.max = self.max.wrapping_add(length);
    }

    /// Adds an alternation. In an atomic group, Java goes on counting `max` from the
    /// longest branch, and doesn't treat the length as varying.
    fn add_alternation(&mut self, nodes: &[Node], atomic: bool) {
        let branches: Vec<Lengths> = nodes.iter().map(Lengths::of).collect();
        self.valid &= branches.iter().all(|b| b.valid);
        let longest = branches.iter().map(|b| b.total).max().unwrap_or(0);
        self.total = self.total.wrapping_add(longest);
        if atomic {
            self.max = self.max.wrapping_add(longest);
        } else {
            self.max = 0;
            self.fixed = false;
        }
    }

    fn add(&mut self, node: &Node) {
        match node {
            Node::Char(_) | Node::Class(_) => self.add_length(1),
            Node::LineBreak => self.add_length(2),
            Node::Backref { .. } => self.valid = false,
            Node::Group(node) => self.add(node),
            // An alternation directly in an atomic group doesn't end the count of `max` or
            // make the length vary, as far as Java is concerned.
            Node::Atomic(node) => match &**node {
                Node::Alt(nodes) => self.add_alternation(nodes, true),
                node => self.add(node),
            },
            Node::Concat(nodes) => nodes.iter().for_each(|node| self.add(node)),
            Node::Alt(nodes) => self.add_alternation(nodes, false),
            Node::Repeat {
                node,
                lo,
                hi,
                greedy,
                possessive,
                of_group,
            } => {
                let count = i32::try_from(*hi).unwrap_or(i32::MAX);
                let body = Lengths::of(node);
                if node.is_single_char() && !of_group {
                    // A repeat checks for overflow like a group does, unless it is `?` or
                    // greedy and written with `*`, `+` or `{n,}`.
                    let max = self.max.wrapping_add(count);
                    let checked = (*lo, *hi) != (0, 1)
                        && (!*greedy || *possessive || *hi != usize::MAX);
                    self.valid &= !checked || max >= self.max;
                    self.total = self.total.wrapping_add(count);
                    self.max = max;
                } else if (*lo, *hi) == (0, 1) {
                    self.valid &= body.valid;
                    if *of_group {
                        // an optional group is an alternation for Java
                        self.total = self.total.wrapping_add(body.total.max(0));
                        self.max = 0;
                    } else {
                        self.add_length(body.total);
                    }
                } else {
                    // A possessive repeat doesn't need a body of fixed length.
                    let max = self.max.wrapping_add(body.total.wrapping_mul(count));
                    self.valid &=
                        body.valid && (body.fixed || *possessive) && max >= self.max;
                    self.max = max;
                    self.total = self.total.wrapping_add(body.total.wrapping_mul(count));
                }
                self.fixed &= body.fixed && lo == hi;
            }
            // a lookaround inside matches nothing, so it doesn't add to the length
            Node::Empty | Node::Look(..) | Node::Assertion(_) => {}
        }
    }
}

/// A lookbehind, which Java runs from the shortest length to its maximum length. When the
/// maximum has wrapped around to `i32::MIN + k`, Java's search only reaches back when it is
/// at least `k` UTF-16 units into the text, here approximated by `k` characters.
fn lookbehind(
    ix: usize,
    look: Look,
    child: Node,
    has_unbounded_repeat: bool,
) -> Result<Node> {
    let lengths = Lengths::of(&child);
    if !lengths.valid || has_unbounded_repeat {
        return Err(error(
            ix,
            "Look-behind group does not have an obvious maximum length",
        ));
    }
    let node = Node::Look(look, Box::new(child));
    if lengths.total >= 0 {
        return Ok(node);
    }
    let k = i64::from(lengths.total) - i64::from(i32::MIN);
    // no text is that long
    if k >= 1 << 30 {
        return Ok(match look {
            Look::BehindNeg => Node::Empty,
            _ => never(),
        });
    }
    if k == 0 {
        return Ok(node);
    }
    let far_enough = Node::Repeat {
        node: Box::new(Node::Class(CharSet::from_range(0, 0x10FFFF))),
        lo: k as usize,
        hi: k as usize,
        greedy: true,
        possessive: false,
        of_group: false,
    };
    Ok(match look {
        Look::BehindNeg => Node::Alt(vec![
            Node::Look(Look::BehindNeg, Box::new(far_enough)),
            node,
        ]),
        _ => Node::Concat(vec![Node::Look(Look::Behind, Box::new(far_enough)), node]),
    })
}

struct Parser<'a> {
    re: &'a str,
    flags: u32,
    /// Capturing groups opened so far.
    groups: usize,
    group_names: HashMap<String, usize>,
    backref_case: Option<BackrefCase>,
    /// Repeats of a zero-width group that Java rejects in a lookbehind, which are dropped
    /// from the tree.
    unbounded_repeats: usize,
    /// Alternations and quantifiers parsed so far.
    branches_and_repeats: usize,
}

/// One item of a character class.
enum ClassItem {
    /// A code point, which can be a lone surrogate.
    Char(u32),
    Set(CharSet),
}

/// How an atom was written, which matters when it is repeated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtomKind {
    /// A capturing group. `complex` is whether it contains an alternation or a quantifier.
    Capture {
        complex: bool,
    },
    /// Any other group.
    Group,
    Other,
}

impl Parser<'_> {
    fn flag(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }

    fn unicode_case(&self) -> bool {
        self.flag(UNICODE_CASE)
    }

    fn case_pairs(&self) -> &'static [(u32, u32)] {
        if self.unicode_case() {
            tables::CASEI_UNICODE
        } else {
            tables::CASEI_ASCII
        }
    }

    fn peek(&self, ix: usize) -> Option<char> {
        self.re[ix..].chars().next()
    }

    fn byte(&self, ix: usize) -> Option<u8> {
        self.re.as_bytes().get(ix).copied()
    }

    /// Skips whitespace and `#` comments when the `x` flag is set.
    fn skip_space(&self, mut ix: usize) -> usize {
        if !self.flag(COMMENTS) {
            return ix;
        }
        let bytes = self.re.as_bytes();
        while ix < bytes.len() {
            match bytes[ix] {
                b' ' | b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r' => ix += 1,
                b'#' => {
                    while ix < bytes.len() && bytes[ix] != b'\n' && bytes[ix] != b'\r' {
                        ix += 1;
                    }
                }
                _ => break,
            }
        }
        ix
    }

    /// Reads up to `max` digits in `radix` at `ix`, returning each with the position after
    /// it. With the `x` flag, Java skips spaces between the digits, and before the first one
    /// if `skip_first`.
    fn digits(
        &self,
        mut ix: usize,
        radix: u32,
        max: usize,
        skip_first: bool,
    ) -> Vec<(u32, usize)> {
        let mut digits = Vec::new();
        while digits.len() < max {
            let at = if digits.is_empty() && !skip_first {
                ix
            } else {
                self.skip_space(ix)
            };
            match self.peek(at).and_then(|c| c.to_digit(radix)) {
                Some(d) => {
                    ix = at + 1;
                    digits.push((d, ix));
                }
                None => break,
            }
        }
        digits
    }

    /// Adds the case variants of the characters in `set`, if matching is case-insensitive.
    fn fold_case(&self, set: &mut CharSet) {
        if self.flag(CASE_INSENSITIVE) {
            set.add_case_variants(self.case_pairs());
        }
    }

    fn literal(&self, c: char) -> Node {
        if self.flag(CASE_INSENSITIVE) {
            let mut set = CharSet::from_char(c);
            self.fold_case(&mut set);
            Node::Class(set)
        } else {
            Node::Char(c)
        }
    }

    /// A literal given by its code point. A lone surrogate can't occur in UTF-8 text, so it
    /// never matches.
    fn literal_code_point(&self, c: u32) -> Node {
        char::from_u32(c).map_or_else(never, |c| self.literal(c))
    }

    /// The set for a single character in a class.
    fn class_char(&self, c: u32) -> CharSet {
        let mut set = CharSet::from_range(c, c);
        self.fold_case(&mut set);
        set
    }

    /// The set for the range `lo-hi` in a class. With `(?iu)`, Java matches a character if
    /// it, its upper case, its lower case, or the lower case of its upper case is in the
    /// range, which isn't the same as adding the case variants of the characters in the
    /// range, as it does for a single character.
    fn class_range_set(&self, lo: u32, hi: u32) -> CharSet {
        let mut set = CharSet::from_range(lo, hi);
        if !self.flag(CASE_INSENSITIVE) {
            return set;
        }
        if !self.unicode_case() {
            set.add_case_variants(tables::CASEI_ASCII);
            return set;
        }
        static CASED: LazyLock<Vec<[u32; 4]>> = LazyLock::new(|| {
            let map = |table: &[(u32, u32)], c: u32| match table
                .binary_search_by_key(&c, |&(from, _)| from)
            {
                Ok(i) => table[i].1,
                Err(_) => c,
            };
            let mut cased: Vec<u32> = (tables::TO_UPPER.iter())
                .chain(tables::TO_LOWER)
                .map(|&(c, _)| c)
                .collect();
            cased.sort_unstable();
            cased.dedup();
            cased
                .into_iter()
                .map(|c| {
                    let upper = map(tables::TO_UPPER, c);
                    [
                        c,
                        upper,
                        map(tables::TO_LOWER, c),
                        map(tables::TO_LOWER, upper),
                    ]
                })
                .collect()
        });
        let range = lo..=hi;
        let variants: Vec<(u32, u32)> = CASED
            .iter()
            .filter(|mappings| mappings[1..].iter().any(|m| range.contains(m)))
            .map(|mappings| (mappings[0], mappings[0]))
            .collect();
        set.union(&CharSet::from_table(&variants));
        set
    }

    /// The text quoted by a `\Q` at `ix`, which runs to the next `\E` or the end of the
    /// pattern, and the position after it.
    fn quoted(&self, ix: usize) -> (usize, &str) {
        let start = ix + 2;
        match self.re[start..].find("\\E") {
            Some(len) => (start + len + 2, &self.re[start..start + len]),
            None => (self.re.len(), &self.re[start..]),
        }
    }

    fn parse_alt(&mut self, ix: usize, depth: usize) -> Result<(usize, Node)> {
        let (mut ix, first) = self.parse_seq(ix, depth)?;
        if self.byte(ix) != Some(b'|') {
            return Ok((ix, first));
        }
        self.branches_and_repeats += 1;
        let mut branches = vec![first];
        while self.byte(ix) == Some(b'|') {
            let (next, branch) = self.parse_seq(ix + 1, depth)?;
            branches.push(branch);
            ix = next;
        }
        Ok((ix, Node::Alt(branches)))
    }

    fn parse_seq(&mut self, mut ix: usize, depth: usize) -> Result<(usize, Node)> {
        let mut children = Vec::new();
        loop {
            ix = self.skip_space(ix);
            match self.byte(ix) {
                None | Some(b'|') | Some(b')') => break,
                _ => {}
            }
            if self.re[ix..].starts_with("\\Q") {
                // Java treats `\Q...\E` like the quoted characters written out, so a
                // quantifier applies to the last one, or to what came before an empty quote.
                let (next, text) = self.quoted(ix);
                children.extend(text.chars().map(|c| self.literal(c)));
                ix = next;
                match children.pop() {
                    Some(last) => {
                        let (next, last) =
                            self.parse_quantifier(ix, last, AtomKind::Other)?;
                        ix = next;
                        children.push(last);
                    }
                    None => ix = self.after_nothing(ix)?.0,
                }
                continue;
            }
            let (next, piece) = match self.parse_atom(ix, depth)? {
                (next, Some((atom, kind))) => self.parse_quantifier(next, atom, kind)?,
                (next, None) => self.after_nothing(next)?,
            };
            ix = next;
            match piece {
                Node::Empty => {}
                Node::Concat(parts) => children.extend(parts),
                piece => children.push(piece),
            }
        }
        Ok((
            ix,
            match children.len() {
                0 => Node::Empty,
                1 => children.pop().unwrap(),
                _ => Node::Concat(children),
            },
        ))
    }

    /// What follows something that can't be repeated, like `(?i)`: Java accepts a counted
    /// repeat there, and ignores it, but rejects the other quantifiers.
    fn after_nothing(&mut self, ix: usize) -> Result<(usize, Node)> {
        let at = self.skip_space_and_empty_quotes(ix);
        if self.byte(at) == Some(b'{') {
            return self.parse_quantifier(ix, Node::Empty, AtomKind::Other);
        }
        self.no_quantifier(ix)?;
        Ok((ix, Node::Empty))
    }

    /// Fails if a quantifier follows something that can't be repeated, like `(?i)`.
    fn no_quantifier(&self, ix: usize) -> Result<()> {
        let ix = self.skip_space_and_empty_quotes(ix);
        match self.byte(ix) {
            Some(c @ (b'?' | b'*' | b'+')) => Err(error(
                ix,
                &format!("Dangling meta character '{}'", char::from(c)),
            )),
            Some(b'{') => Err(error(ix, "Illegal repetition")),
            _ => Ok(()),
        }
    }

    /// Java drops an empty `\Q\E` before parsing, so a quantifier after one applies to the
    /// atom before it, as in `(?:ab)\Q\E+`.
    fn parse_quantifier(
        &mut self,
        ix: usize,
        atom: Node,
        kind: AtomKind,
    ) -> Result<(usize, Node)> {
        let ix = self.skip_space_and_empty_quotes(ix);
        let (ix, lo, hi) = match self.byte(ix) {
            Some(b'?') => (ix + 1, 0, 1),
            Some(b'*') => (ix + 1, 0, usize::MAX),
            Some(b'+') => (ix + 1, 1, usize::MAX),
            Some(b'{') => self.parse_braces(ix)?,
            _ => return Ok((ix, atom)),
        };
        // Java doesn't count a repeat with a fixed number of iterations as complex
        if lo != hi {
            self.branches_and_repeats += 1;
        }
        let ix = self.skip_space_and_empty_quotes(ix);
        let (mut ix, greedy, possessive) = match self.byte(ix) {
            Some(b'?') => (ix + 1, false, false),
            Some(b'+') => (ix + 1, true, true),
            _ => (ix, true, false),
        };
        // Java parses a counted repeat right after a quantifier, with a `?` or `+` after it,
        // and then ignores them.
        while self.byte(self.skip_space_and_empty_quotes(ix)) == Some(b'{') {
            ix = self.skip_space_and_empty_quotes(
                self.parse_braces(self.skip_space_and_empty_quotes(ix))?.0,
            );
            if matches!(self.byte(ix), Some(b'?' | b'+')) {
                ix += 1;
            }
        }
        self.no_quantifier(ix)?;
        let of_group = kind != AtomKind::Other;
        let zero_width = atom.is_zero_width();
        // Java runs a zero-width group a second time when the repeat needs two iterations,
        // and the second one sees the groups the first one set. Only a repeat can do that.
        let sees_own_groups = zero_width && lo >= 2 && self.refers_to_own_groups(&atom);
        let node = if zero_width && !sees_own_groups {
            // A zero-width expression matches the same however often it is repeated, so the
            // repeat goes away. Java still checks it in a lookbehind, where a repeated
            // group needs a body of fixed length unless it is possessive.
            if of_group && (lo, hi) != (0, 1) && !possessive {
                let body = Lengths::of(&atom);
                self.unbounded_repeats += usize::from(!(body.valid && body.fixed));
            }
            match (atom, lo, hi) {
                (Node::Empty, ..) => Node::Empty,
                (atom, _, 0) => Self::repeated_zero_times(atom),
                // Java runs a capturing group that may repeat more than once, lazily or not,
                // but doesn't set it
                (Node::Group(body), 0, 2..)
                    if kind == AtomKind::Capture { complex: false } && !possessive =>
                {
                    let body = Node::Alt(if greedy {
                        vec![*body, Node::Empty]
                    } else {
                        vec![Node::Empty, *body]
                    });
                    Node::Concat(vec![
                        Node::Alt(vec![Node::Group(Box::new(never())), Node::Empty]),
                        body,
                    ])
                }
                (atom, 0, _) if !greedy => Node::Alt(vec![Node::Empty, atom]),
                (atom, 0, _) => Node::Alt(vec![atom, Node::Empty]),
                (atom, ..) => atom,
            }
        } else if hi == 0 {
            Self::repeated_zero_times(atom)
        } else {
            // Java doesn't backtrack into a body with a fixed length, which only makes a
            // difference with `\R`. An optional group is an alternation, which does.
            let fixed = !(of_group && (lo, hi) == (0, 1))
                && atom.any(&|n| matches!(n, Node::LineBreak))
                && Lengths::of(&atom).fixed;
            Node::Repeat {
                node: Box::new(if fixed {
                    Node::Atomic(Box::new(atom))
                } else {
                    atom
                }),
                lo,
                hi,
                greedy,
                possessive,
                of_group,
            }
        };
        let node = if possessive {
            Node::Atomic(Box::new(node))
        } else {
            node
        };
        Ok((ix, node))
    }

    /// An atom repeated zero times. Java doesn't run it, but a group in it still counts in
    /// the numbering, and stays unset. That needs an alternative that never matches, as
    /// fancy-regex can set a group in a repeat of zero iterations once the pattern needs
    /// its VM.
    fn repeated_zero_times(atom: Node) -> Node {
        if !atom.has_group() {
            return Node::Empty;
        }
        Node::Alt(vec![
            Node::Empty,
            Node::Concat(vec![
                Node::Look(Look::AheadNeg, Box::new(Node::Empty)),
                atom,
            ]),
        ])
    }

    /// Whether `atom`, which was just parsed, has a backreference to a group in it.
    fn refers_to_own_groups(&self, atom: &Node) -> bool {
        let count = std::cell::Cell::new(0);
        atom.any(&|n| {
            count.set(count.get() + usize::from(matches!(n, Node::Group(_))));
            false
        });
        let first = self.groups - count.get();
        atom.any(&|n| {
            matches!(n, Node::Backref { group, .. } if *group > first && *group <= self.groups)
        })
    }

    /// Parses `{n}`, `{n,}` or `{n,m}` starting at the `{`.
    fn parse_braces(&self, start: usize) -> Result<(usize, usize, usize)> {
        // With the `x` flag Java skips spaces in the braces, except before the first number.
        let number = |ix: usize, skip_space: bool| -> Result<Option<(usize, usize)>> {
            let digits = self.digits(ix, 10, usize::MAX, skip_space);
            let Some(&(_, end)) = digits.last() else {
                return Ok(None);
            };
            let n = digits
                .iter()
                .fold(0u64, |n, &(d, _)| (n * 10 + u64::from(d)).min(1 << 32));
            match usize::try_from(n) {
                Ok(n) if n <= i32::MAX as usize => Ok(Some((end, n))),
                _ => Err(error(ix, "Illegal repetition range")),
            }
        };
        let Some((ix, lo)) = number(start + 1, false)? else {
            return Err(error(start, "Illegal repetition"));
        };
        let ix = self.skip_space(ix);
        let (ix, hi) = match self.byte(ix) {
            Some(b'}') => (ix, lo),
            Some(b',') => match number(ix + 1, true)? {
                Some((next, hi)) => (self.skip_space(next), hi),
                None => (self.skip_space(ix + 1), usize::MAX),
            },
            _ => return Err(error(ix, "Unclosed counted closure")),
        };
        if self.byte(ix) != Some(b'}') {
            return Err(error(ix, "Unclosed counted closure"));
        }
        if hi < lo {
            return Err(error(start, "Illegal repetition range"));
        }
        Ok((ix + 1, lo, hi))
    }

    /// Parses one atom, or `None` for something that matches nothing and can't be
    /// repeated, like `(?i)`.
    fn parse_atom(
        &mut self,
        ix: usize,
        depth: usize,
    ) -> Result<(usize, Option<(Node, AtomKind)>)> {
        let c = self.peek(ix).unwrap();
        let next = ix + c.len_utf8();
        let (next, node) = match c {
            '(' => return self.parse_group(ix, depth),
            '[' => {
                let (next, set) = self.parse_class(ix, depth)?;
                (next, Node::Class(set))
            }
            '\\' => self.parse_escape(ix)?,
            '.' => {
                let mut set = if self.flag(DOTALL) {
                    CharSet::new()
                } else if self.flag(UNIX_LINES) {
                    CharSet::from_char('\n')
                } else {
                    CharSet::from_chars(['\n', '\r', '\u{85}', '\u{2028}', '\u{2029}'])
                };
                set.negate();
                (next, Node::Class(set))
            }
            '^' => (
                next,
                Node::Assertion(if self.flag(MULTILINE) {
                    Assertion::StartLine {
                        unix_lines: self.flag(UNIX_LINES),
                    }
                } else {
                    Assertion::StartText
                }),
            ),
            '$' => (
                next,
                Node::Assertion(if self.flag(MULTILINE) {
                    Assertion::EndLine {
                        unix_lines: self.flag(UNIX_LINES),
                    }
                } else {
                    Assertion::EndTextOrFinalTerminator {
                        unix_lines: self.flag(UNIX_LINES),
                    }
                }),
            ),
            '*' | '+' | '?' => {
                return Err(error(ix, &format!("Dangling meta character '{c}'")));
            }
            // A counted repeat of nothing is accepted, and matches empty. `after_nothing`
            // reads the braces, and rejects them if they aren't a counted repeat.
            '{' => return Ok((ix, None)),
            c => (next, self.literal(c)),
        };
        Ok((next, Some((node, AtomKind::Other))))
    }

    fn parse_group(
        &mut self,
        ix: usize,
        depth: usize,
    ) -> Result<(usize, Option<(Node, AtomKind)>)> {
        let depth = depth + 1;
        if depth >= MAX_DEPTH {
            return Err(too_deep());
        }
        let saved_flags = self.flags;
        enum Kind {
            Capture(Option<String>),
            NonCapture,
            Atomic,
            Look(Look),
        }
        // With the `x` flag, Java skips spaces before the `?`, and after a `<`
        let question = self.skip_space(ix + 1);
        let (body, kind) = if self.byte(question) == Some(b'?') {
            let at = question + 1;
            match self.byte(at) {
                Some(b':') => (at + 1, Kind::NonCapture),
                Some(b'>') => (at + 1, Kind::Atomic),
                Some(b'=') => (at + 1, Kind::Look(Look::Ahead)),
                Some(b'!') => (at + 1, Kind::Look(Look::AheadNeg)),
                Some(b'<') => {
                    let after = self.skip_space(at + 1);
                    match self.byte(after) {
                        Some(b'=') => (after + 1, Kind::Look(Look::Behind)),
                        Some(b'!') => (after + 1, Kind::Look(Look::BehindNeg)),
                        _ => {
                            let (end, name) = self.parse_group_name(after)?;
                            (end, Kind::Capture(Some(name)))
                        }
                    }
                }
                _ => match self.parse_flags(at)? {
                    // `(?flags)` changes the flags for the rest of the enclosing group
                    (end, false) => return Ok((end, None)),
                    (end, true) => (end, Kind::NonCapture),
                },
            }
        } else {
            (ix + 1, Kind::Capture(None))
        };

        if let Kind::Capture(ref name) = kind {
            self.groups += 1;
            if let Some(name) = name {
                if self.group_names.contains_key(name) {
                    return Err(error(
                        ix,
                        &format!("Named capturing group <{name}> is already defined"),
                    ));
                }
                self.group_names.insert(name.clone(), self.groups);
            }
        }
        let unbounded_repeats = self.unbounded_repeats;
        let branches_and_repeats = self.branches_and_repeats;
        let (end, child) = self.parse_alt(body, depth)?;
        let has_unbounded_repeat = self.unbounded_repeats > unbounded_repeats;
        if self.byte(end) != Some(b')') {
            return Err(error(end, "Unclosed group"));
        }
        self.flags = saved_flags;
        if matches!(kind, Kind::Look(_)) {
            // Java ignores what is inside a lookaround when it looks at the groups and
            // repeats around it
            self.unbounded_repeats = unbounded_repeats;
            self.branches_and_repeats = branches_and_repeats;
        }
        let node = match kind {
            Kind::Capture(_) => (
                Node::Group(Box::new(child)),
                AtomKind::Capture {
                    complex: self.branches_and_repeats > branches_and_repeats,
                },
            ),
            Kind::NonCapture => (child, AtomKind::Group),
            Kind::Atomic => (Node::Atomic(Box::new(child)), AtomKind::Group),
            Kind::Look(look @ (Look::Behind | Look::BehindNeg)) => (
                lookbehind(ix, look, child, has_unbounded_repeat)?,
                AtomKind::Group,
            ),
            Kind::Look(look) => (Node::Look(look, Box::new(child)), AtomKind::Group),
        };
        Ok((end + 1, Some(node)))
    }

    /// Parses a group name after `(?<`, returning the position after the `>`. With the `x`
    /// flag, Java skips spaces in the name.
    fn parse_group_name(&self, ix: usize) -> Result<(usize, String)> {
        let mut at = self.skip_space(ix);
        if !matches!(self.byte(at), Some(b) if b.is_ascii_alphabetic()) {
            return Err(error(
                at,
                "capturing group name does not start with a Latin letter",
            ));
        }
        let mut name = String::new();
        loop {
            match self.byte(at) {
                Some(b) if b.is_ascii_alphanumeric() => name.push(char::from(b)),
                Some(b'>') => return Ok((at + 1, name)),
                _ => {
                    return Err(error(
                        at,
                        "named capturing group is missing trailing '>'",
                    ));
                }
            }
            at = self.skip_space(at + 1);
        }
    }

    /// Parses inline flags starting after `(?`. Returns the position after the closing `)` or
    /// `:`, and whether it was a `:`, which starts a group the flags apply to.
    fn parse_flags(&mut self, mut ix: usize) -> Result<(usize, bool)> {
        let mut negate = false;
        loop {
            ix = self.skip_space(ix);
            let Some(c) = self.peek(ix) else {
                return Err(error(ix, "Unknown inline modifier"));
            };
            let flag = match c {
                'i' => CASE_INSENSITIVE,
                'm' => MULTILINE,
                's' => DOTALL,
                'u' => UNICODE_CASE,
                'x' => COMMENTS,
                'd' => UNIX_LINES,
                // `U` also turns Unicode case folding on and off
                'U' => UNICODE_CHARACTER_CLASS | UNICODE_CASE,
                'c' => return Err(unsupported("the CANON_EQ flag (?c)")),
                '-' if !negate => {
                    negate = true;
                    ix += 1;
                    continue;
                }
                ')' => return Ok((ix + 1, false)),
                ':' => return Ok((ix + 1, true)),
                _ => return Err(error(ix, "Unknown inline modifier")),
            };
            if negate {
                self.flags &= !flag;
            } else {
                self.flags |= flag;
            }
            ix += 1;
        }
    }

    // --- escapes ---

    /// Parses an escape outside a character class, starting at the `\`.
    fn parse_escape(&mut self, ix: usize) -> Result<(usize, Node)> {
        let Some(c) = self.peek(ix + 1) else {
            return Err(error(ix, "Unexpected internal error"));
        };
        let after = ix + 1 + c.len_utf8();
        let assertion = |a| Ok((after, Node::Assertion(a)));
        // `\Q...\E` is handled by parse_seq
        debug_assert!(c != 'Q');
        match c {
            '1'..='9' => return self.parse_backref(ix + 1),
            'k' => return self.parse_named_backref(ix),
            'b' | 'B' => {
                // only exactly `\b{g}` is a grapheme cluster boundary, `\b{2}` is a repeat
                if c == 'b' && self.re[after..].starts_with("{g}") {
                    return Err(unsupported("grapheme cluster boundaries \\b{g}"));
                }
                return assertion(Assertion::WordBoundary {
                    unicode: self.flag(UNICODE_CHARACTER_CLASS),
                    negated: c == 'B',
                });
            }
            'A' => return assertion(Assertion::StartText),
            'z' => return assertion(Assertion::EndText),
            'Z' => {
                return assertion(Assertion::EndTextOrFinalTerminator {
                    unix_lines: self.flag(UNIX_LINES),
                });
            }
            'G' => return assertion(Assertion::PreviousMatchEnd),
            'R' => return Ok((after, Node::LineBreak)),
            'X' => return Err(unsupported("grapheme clusters \\X")),
            _ => {}
        }
        let (next, item) = self.parse_class_escape(ix)?;
        Ok((
            next,
            match item {
                ClassItem::Char(c) => self.literal_code_point(c),
                ClassItem::Set(set) => Node::Class(set),
            },
        ))
    }

    /// Parses `\` followed by digits as a backreference. Java reads as many digits as still
    /// name a group that has been opened, and always at least the first one.
    fn parse_backref(&mut self, ix: usize) -> Result<(usize, Node)> {
        let mut group = 0;
        let mut end = ix;
        for (d, next) in self.digits(ix, 10, usize::MAX, false) {
            let longer = group * 10 + d as usize;
            if end > ix && longer > self.groups {
                break;
            }
            group = longer;
            end = next;
        }
        Ok((end, self.backref(group)?))
    }

    fn parse_named_backref(&mut self, ix: usize) -> Result<(usize, Node)> {
        let start = self.skip_space(ix + 2);
        if self.byte(start) != Some(b'<') {
            return Err(error(
                start,
                "\\k is not followed by '<' for named capturing group",
            ));
        }
        let (end, name) = self.parse_group_name(start + 1)?;
        let Some(&group) = self.group_names.get(&name) else {
            return Err(error(
                ix,
                &format!("named capturing group <{name}> does not exist"),
            ));
        };
        Ok((end, self.backref(group)?))
    }

    fn backref(&mut self, group: usize) -> Result<Node> {
        let case_insensitive = self.flag(CASE_INSENSITIVE);
        if case_insensitive {
            let case = if self.unicode_case() {
                BackrefCase::Unicode
            } else {
                BackrefCase::Ascii
            };
            // fancy-regex compares case-insensitive backreferences the same way for the whole
            // pattern
            if self.backref_case.is_some_and(|c| c != case) {
                return Err(unsupported(
                    "case-insensitive backreferences with and without Unicode case",
                ));
            }
            self.backref_case = Some(case);
        }
        Ok(Node::Backref {
            group,
            case_insensitive,
        })
    }

    /// Parses an escape that stands for a character or a set of characters, starting at the
    /// `\`. These are the escapes that are valid inside a character class.
    fn parse_class_escape(&self, ix: usize) -> Result<(usize, ClassItem)> {
        let Some(c) = self.peek(ix + 1) else {
            return Err(error(ix, "Unexpected internal error"));
        };
        let after = ix + 1 + c.len_utf8();
        let ch = |c: char| Ok((after, ClassItem::Char(c as u32)));
        let set = |table: &[(u32, u32)], negated: bool| {
            let mut set = CharSet::from_table(table);
            if negated {
                set.negate();
            }
            Ok((after, ClassItem::Set(set)))
        };
        let pick = |ascii, unicode| {
            if self.flag(UNICODE_CHARACTER_CLASS) {
                unicode
            } else {
                ascii
            }
        };
        match c {
            't' => ch('\t'),
            'n' => ch('\n'),
            'r' => ch('\r'),
            'f' => ch('\u{C}'),
            'a' => ch('\u{7}'),
            'e' => ch('\u{1B}'),
            '0' => self.parse_octal(ix),
            'x' => self.parse_hex(ix),
            'u' => self.parse_unicode_escape(ix),
            'c' => match self.peek(self.skip_space(after)) {
                Some(x) => Ok((
                    self.skip_space(after) + x.len_utf8(),
                    ClassItem::Char(x as u32 ^ 0x40),
                )),
                None => Err(error(ix, "Illegal control escape sequence")),
            },
            'd' | 'D' => set(pick(tables::DIGIT, tables::UNICODE_DIGIT), c == 'D'),
            'w' | 'W' => set(pick(tables::WORD, tables::UNICODE_WORD), c == 'W'),
            's' | 'S' => set(pick(tables::SPACE, tables::UNICODE_SPACE), c == 'S'),
            'h' | 'H' => set(tables::HORIZONTAL_SPACE, c == 'H'),
            'v' | 'V' => set(tables::VERTICAL_SPACE, c == 'V'),
            'p' | 'P' => self.parse_property(ix, c == 'P'),
            'N' => Err(unsupported("named characters \\N{...}")),
            c if c.is_ascii_alphanumeric() => {
                Err(error(ix, "Illegal/unsupported escape sequence"))
            }
            c => ch(c),
        }
    }

    /// `\0n`, `\0nn` or `\0mnn` with octal digits, where `m` is at most 3.
    fn parse_octal(&self, ix: usize) -> Result<(usize, ClassItem)> {
        let digits = self.digits(ix + 2, 8, 3, true);
        let n = match digits.as_slice() {
            [] => return Err(error(ix, "Illegal octal escape sequence")),
            [(m, _), ..] if digits.len() == 3 && *m > 3 => 2,
            _ => digits.len(),
        };
        let value = digits[..n].iter().fold(0, |acc, (d, _)| acc * 8 + d);
        Ok((digits[n - 1].1, ClassItem::Char(value)))
    }

    /// `\xhh` or `\x{h...h}`.
    fn parse_hex(&self, ix: usize) -> Result<(usize, ClassItem)> {
        let value = |digits: &[(u32, usize)]| {
            digits
                .iter()
                .fold(0u32, |v, &(d, _)| v.saturating_mul(16).saturating_add(d))
        };
        let brace = self.skip_space(ix + 2);
        if self.byte(brace) == Some(b'{') {
            let digits = self.digits(brace + 1, 16, usize::MAX, true);
            let close = digits.last().map(|&(_, end)| self.skip_space(end));
            let Some(close) = close.filter(|&close| self.byte(close) == Some(b'}'))
            else {
                return Err(error(ix, "Unclosed hexadecimal escape sequence"));
            };
            match value(&digits) {
                v if v <= 0x10FFFF => Ok((close + 1, ClassItem::Char(v))),
                _ => Err(error(ix, "Hexadecimal codepoint is too big")),
            }
        } else {
            match self.digits(ix + 2, 16, 2, true).as_slice() {
                digits @ [_, (_, end)] => Ok((*end, ClassItem::Char(value(digits)))),
                _ => Err(error(ix, "Illegal hexadecimal escape sequence")),
            }
        }
    }

    /// `\uhhhh`. Java combines a high surrogate escape followed by a low surrogate escape into
    /// one character.
    fn parse_unicode_escape(&self, ix: usize) -> Result<(usize, ClassItem)> {
        let four = |at: usize| -> Option<(usize, u32)> {
            match self.digits(at, 16, 4, true).as_slice() {
                digits @ [.., (_, end)] if digits.len() == 4 => {
                    Some((*end, digits.iter().fold(0, |v, &(d, _)| v * 16 + d)))
                }
                _ => None,
            }
        };
        let Some((end, value)) = four(ix + 2) else {
            return Err(error(ix, "Illegal Unicode escape sequence"));
        };
        if (0xD800..0xDC00).contains(&value)
            && self.re[end..].starts_with("\\u")
            && let Some((next, low @ 0xDC00..=0xDFFF)) = four(end + 2)
        {
            let c = 0x10000 + ((value - 0xD800) << 10) + (low - 0xDC00);
            return Ok((next, ClassItem::Char(c)));
        }
        Ok((end, ClassItem::Char(value)))
    }

    /// `\p{name}`, `\pL`, and their negations with `\P`.
    fn parse_property(&self, ix: usize, negated: bool) -> Result<(usize, ClassItem)> {
        // With the `x` flag, Java skips spaces before the name, but not in it
        let start = self.skip_space(ix + 2);
        let (end, name) = match self.peek(start) {
            Some('{') => {
                let name = self.skip_space(start + 1);
                let Some(len) = self.re[name..].find('}') else {
                    return Err(error(ix, "Unclosed character family"));
                };
                if len == 0 {
                    return Err(error(ix, "Empty character family"));
                }
                (name + len + 1, &self.re[name..name + len])
            }
            Some(c) => (start + c.len_utf8(), &self.re[start..start + c.len_utf8()]),
            None => return Err(error(ix, "Illegal character family")),
        };
        let Some(mut set) = property::lookup(
            name,
            self.flag(UNICODE_CHARACTER_CLASS),
            self.flag(CASE_INSENSITIVE),
        ) else {
            return Err(error(
                ix,
                &format!("Unknown character property name {{{name}}}"),
            ));
        };
        if negated {
            set.negate();
        }
        Ok((end, ClassItem::Set(set)))
    }

    // --- character classes ---

    /// Parses a character class starting at the `[`, returning the position after the `]`.
    fn parse_class(&self, ix: usize, depth: usize) -> Result<(usize, CharSet)> {
        let depth = depth + 1;
        if depth >= MAX_DEPTH {
            return Err(too_deep());
        }
        let mut ix = ix + 1;
        let negated = self.byte(ix) == Some(b'^');
        if negated {
            ix += 1;
        }
        let (ix, set) = self.parse_class_body(ix, depth)?;
        let mut set = set.unwrap_or_default();
        if negated {
            set.negate();
        }
        // parse_class_body stops at the closing `]`
        Ok((ix + 1, set))
    }

    /// Parses the items of a character class up to its closing `]`, and returns the position
    /// of the `]` with the set, or `None` if there were no items. A `]` at the start of the
    /// class is a literal.
    ///
    /// `A&&B` is the intersection of `A` with everything after the `&&`, so `[a&&b&&c]` is
    /// `a ∩ b ∩ c`. A `&&` followed by `]` or `&` does nothing, so `[a&&&b]` is the union of
    /// `a`, `&` and `b`, unless nothing came before it either, which is an error.
    ///
    /// The characters in a `\Q...\E` are literals, but the last one can start a range and
    /// the first one can end a range, as in `[\Qa\E-c]`.
    fn parse_class_body(
        &self,
        mut ix: usize,
        depth: usize,
    ) -> Result<(usize, Option<CharSet>)> {
        let mut first = true;
        // `None` stands for no items, which is also what an intersection with no items is
        let meet = |left: Option<CharSet>, right: Option<CharSet>| match (left, right) {
            (Some(mut left), Some(right)) => {
                left.intersect(&right);
                Some(left)
            }
            (left, None) => left,
            (None, right) => right,
        };
        // the intersection of the parts before the last `&&`, and the union of the items
        // after it
        let mut intersection: Option<CharSet> = None;
        let mut union: Option<CharSet> = None;
        // the end of the quoted text, while in a `\Q...\E`
        let mut quote: Option<usize> = None;
        loop {
            let set = if let Some(end) = quote {
                let c = self.peek(ix).expect("a quote isn't empty");
                ix += c.len_utf8();
                if ix < end {
                    self.class_char(c as u32)
                } else {
                    ix = self.after_quote(end);
                    quote = None;
                    self.class_range(&mut ix, &mut quote, c as u32)?
                }
            } else {
                ix = self.skip_space(ix);
                let Some(c) = self.peek(ix) else {
                    return Err(error(ix, "Unclosed character class"));
                };
                match c {
                    ']' if !first => return Ok((ix, meet(intersection, union))),
                    '[' => {
                        let (next, set) = self.parse_class(ix, depth)?;
                        ix = next;
                        set
                    }
                    '&' if self.re[ix..].starts_with("&&") => {
                        let after = self.skip_space(ix + 2);
                        if matches!(self.peek(after), Some(']' | '&')) {
                            if union.is_none() {
                                return Err(error(ix, "Bad class syntax"));
                            }
                            ix += 2;
                            first = false;
                            continue;
                        }
                        // intersection is associative, so `a ∩ (b ∩ c)` can be worked out
                        // from the left, without recursing for each `&&`
                        intersection = meet(intersection, union.take());
                        ix += 2;
                        first = false;
                        continue;
                    }
                    '\\' => {
                        if let Some((start, end)) = self.quote_at(ix) {
                            // an empty quote changes nothing, not even `first`
                            if start == end {
                                ix = self.after_quote(end);
                            } else {
                                ix = start;
                                quote = Some(end);
                            }
                            continue;
                        }
                        let (next, item) = self.parse_class_escape(ix)?;
                        ix = next;
                        match item {
                            ClassItem::Char(lo) => {
                                self.class_range(&mut ix, &mut quote, lo)?
                            }
                            ClassItem::Set(set) => set,
                        }
                    }
                    c => {
                        ix += c.len_utf8();
                        self.class_range(&mut ix, &mut quote, c as u32)?
                    }
                }
            };
            first = false;
            union.get_or_insert_with(CharSet::new).union(&set);
        }
    }

    /// The quoted text of a `\Q` at `ix`, as the positions where it starts and ends.
    fn quote_at(&self, ix: usize) -> Option<(usize, usize)> {
        if !self.re[ix..].starts_with("\\Q") {
            return None;
        }
        let start = ix + 2;
        let end = self.re[start..]
            .find("\\E")
            .map_or(self.re.len(), |len| start + len);
        Some((start, end))
    }

    /// The position after the `\E` that ends quoted text at `end`.
    fn after_quote(&self, end: usize) -> usize {
        if self.re[end..].starts_with("\\E") {
            end + 2
        } else {
            end
        }
    }

    /// Skips spaces with the `x` flag, and empty quotes.
    fn skip_space_and_empty_quotes(&self, mut ix: usize) -> usize {
        loop {
            ix = self.skip_space(ix);
            match self.quote_at(ix) {
                Some((start, end)) if start == end => ix = self.after_quote(end),
                _ => return ix,
            }
        }
    }

    /// The set for the character `lo` in a class, which may be the start of a range. If the
    /// end of the range is the first character of a quote, `quote` is set to the rest of it.
    fn class_range(
        &self,
        ix: &mut usize,
        quote: &mut Option<usize>,
        lo: u32,
    ) -> Result<CharSet> {
        let dash = self.skip_space_and_empty_quotes(*ix);
        if self.byte(dash) != Some(b'-') {
            return Ok(self.class_char(lo));
        }
        let at = self.skip_space_and_empty_quotes(dash + 1);
        let (next, hi) = match self.peek(at) {
            None | Some(']') | Some('[') => return Ok(self.class_char(lo)),
            Some('&') if self.re[at..].starts_with("&&") => {
                return Ok(self.class_char(lo));
            }
            Some('\\') => match self.quote_at(at) {
                Some((start, end)) => {
                    let hi = self.peek(start).expect("a quote isn't empty");
                    let next = start + hi.len_utf8();
                    if next < end {
                        *quote = Some(end);
                        (next, hi as u32)
                    } else {
                        (self.after_quote(end), hi as u32)
                    }
                }
                None => match self.parse_class_escape(at)? {
                    (next, ClassItem::Char(hi)) => (next, hi),
                    (_, ClassItem::Set(_)) => {
                        return Err(error(at, "Illegal character range"));
                    }
                },
            },
            Some(hi) => (at + hi.len_utf8(), hi as u32),
        };
        if hi < lo {
            return Err(error(at, "Illegal character range"));
        }
        *ix = next;
        Ok(self.class_range_set(lo, hi))
    }
}
