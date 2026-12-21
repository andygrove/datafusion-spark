// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Java's `\p{...}` property names. All sets come from JDK 17, see `tests/java/oracle`.

use crate::charset::CharSet;
use crate::tables;

/// The set of characters for the property `name` in `\p{name}`, or `None` if Java doesn't
/// know the name. `unicode` is whether the `U` flag is set, which changes the POSIX classes.
///
/// Java's names, as found by testing JDK 17:
/// - Without a prefix: a general category (case-sensitive, like `Lu`), a POSIX class like
///   `Lower`, a `java...` class, or `all`.
/// - `Is` and one of the properties in [`tables::UNICODE_PROPERTIES`] in any case, a general
///   category, a script in any case, or one of the names without a prefix.
/// - `In` and a block name in any case.
/// - `key=value`, where the key is `gc`/`general_category`, `sc`/`script` or `blk`/`block` in
///   any case.
pub(crate) fn lookup(name: &str, unicode: bool) -> Option<CharSet> {
    if let Some((key, value)) = name.split_once('=') {
        return match key.to_ascii_lowercase().as_str() {
            "general_category" | "gc" => find(tables::GC_VALUES, value)
                .and_then(|category| find(tables::GENERAL_CATEGORIES, category))
                .map(CharSet::from_table),
            "script" | "sc" => script(value),
            "block" | "blk" => block(value),
            _ => None,
        };
    }
    if let Some(rest) = name.strip_prefix("In") {
        return block(rest);
    }
    if let Some(rest) = name.strip_prefix("Is") {
        return find(tables::UNICODE_PROPERTIES, &rest.to_ascii_lowercase())
            .map(CharSet::from_table)
            .or_else(|| unprefixed(rest, unicode))
            .or_else(|| script(rest));
    }
    unprefixed(name, unicode)
}

fn unprefixed(name: &str, unicode: bool) -> Option<CharSet> {
    if name == "all" {
        return Some(CharSet::all());
    }
    posix(name, unicode)
        .or_else(|| java(name))
        .or_else(|| find(tables::GENERAL_CATEGORIES, name))
        .map(CharSet::from_table)
}

fn script(name: &str) -> Option<CharSet> {
    let upper: String = name.to_ascii_uppercase();
    let script = find(tables::SCRIPT_NAMES, &upper)?;
    find(tables::SCRIPTS, script).map(CharSet::from_table)
}

fn block(name: &str) -> Option<CharSet> {
    let upper: String = name.to_ascii_uppercase();
    let block = find(tables::BLOCK_NAMES, &upper)?;
    find(tables::BLOCKS, block).map(CharSet::from_table)
}

/// Looks up `name` in a table sorted by name.
fn find<T: Copy>(table: &[(&str, T)], name: &str) -> Option<T> {
    table
        .binary_search_by(|(key, _)| key.cmp(&name))
        .ok()
        .map(|i| table[i].1)
}

fn posix(name: &str, unicode: bool) -> Option<&'static [(u32, u32)]> {
    use tables::*;
    Some(match (name, unicode) {
        ("Lower", false) => POSIX_LOWER,
        ("Upper", false) => POSIX_UPPER,
        ("ASCII", false) => POSIX_ASCII,
        ("Alpha", false) => POSIX_ALPHA,
        ("Digit", false) => POSIX_DIGIT,
        ("Alnum", false) => POSIX_ALNUM,
        ("Punct", false) => POSIX_PUNCT,
        ("Graph", false) => POSIX_GRAPH,
        ("Print", false) => POSIX_PRINT,
        ("Blank", false) => POSIX_BLANK,
        ("Cntrl", false) => POSIX_CNTRL,
        ("XDigit", false) => POSIX_XDIGIT,
        ("Space", false) => POSIX_SPACE,
        ("Lower", true) => UNICODE_POSIX_LOWER,
        ("Upper", true) => UNICODE_POSIX_UPPER,
        ("ASCII", true) => UNICODE_POSIX_ASCII,
        ("Alpha", true) => UNICODE_POSIX_ALPHA,
        ("Digit", true) => UNICODE_POSIX_DIGIT,
        ("Alnum", true) => UNICODE_POSIX_ALNUM,
        ("Punct", true) => UNICODE_POSIX_PUNCT,
        ("Graph", true) => UNICODE_POSIX_GRAPH,
        ("Print", true) => UNICODE_POSIX_PRINT,
        ("Blank", true) => UNICODE_POSIX_BLANK,
        ("Cntrl", true) => UNICODE_POSIX_CNTRL,
        ("XDigit", true) => UNICODE_POSIX_XDIGIT,
        ("Space", true) => UNICODE_POSIX_SPACE,
        _ => return None,
    })
}

fn java(name: &str) -> Option<&'static [(u32, u32)]> {
    use tables::*;
    Some(match name {
        "javaLowerCase" => JAVA_LOWER_CASE,
        "javaUpperCase" => JAVA_UPPER_CASE,
        "javaTitleCase" => JAVA_TITLE_CASE,
        "javaWhitespace" => JAVA_WHITESPACE,
        "javaSpaceChar" => JAVA_SPACE_CHAR,
        "javaMirrored" => JAVA_MIRRORED,
        "javaLetter" => JAVA_LETTER,
        "javaDigit" => JAVA_DIGIT,
        "javaLetterOrDigit" => JAVA_LETTER_OR_DIGIT,
        "javaAlphabetic" => JAVA_ALPHABETIC,
        "javaIdeographic" => JAVA_IDEOGRAPHIC,
        "javaDefined" => JAVA_DEFINED,
        "javaISOControl" => JAVA_ISO_CONTROL,
        "javaIdentifierIgnorable" => JAVA_IDENTIFIER_IGNORABLE,
        "javaJavaIdentifierStart" => JAVA_JAVA_IDENTIFIER_START,
        "javaJavaIdentifierPart" => JAVA_JAVA_IDENTIFIER_PART,
        "javaUnicodeIdentifierStart" => JAVA_UNICODE_IDENTIFIER_START,
        "javaUnicodeIdentifierPart" => JAVA_UNICODE_IDENTIFIER_PART,
        _ => return None,
    })
}
