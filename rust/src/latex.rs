//! LaTeX -> Unicode text (the subset that occurs in bibliographic fields).

use crate::unicode::{collapse_ws, is_ascii_letter, normalize, Form};

fn accent_punct(c: char) -> Option<&'static str> {
    Some(match c {
        '\'' => "\u{301}",
        '`' => "\u{300}",
        '^' => "\u{302}",
        '"' => "\u{308}",
        '~' => "\u{303}",
        '=' => "\u{304}",
        '.' => "\u{307}",
        _ => return None,
    })
}

fn accent_word(name: &str) -> Option<&'static str> {
    Some(match name {
        "c" => "\u{327}",
        "v" => "\u{30C}",
        "u" => "\u{306}",
        "H" => "\u{30B}",
        "k" => "\u{328}",
        "r" => "\u{30A}",
        "d" => "\u{323}",
        "b" => "\u{331}",
        "t" => "\u{361}",
        _ => return None,
    })
}

fn escape(c: char) -> Option<&'static str> {
    Some(match c {
        '%' => "%",
        '&' => "&",
        '$' => "$",
        '#' => "#",
        '_' => "_",
        '{' => "{",
        '}' => "}",
        ' ' => " ",
        ',' => " ",
        ';' => " ",
        ':' => " ",
        '!' => "",
        '-' => "",
        '/' => "",
        '\\' => " ",
        '@' => "",
        _ => return None,
    })
}

fn drop_arg(name: &str) -> bool {
    matches!(
        name,
        "cite" | "citep" | "citet" | "citeauthor" | "citeyear" | "ref" | "eqref" | "label" | "footnote"
            | "thanks" | "url" | "href" | "hspace" | "vspace" | "includegraphics"
    )
}

fn symbol(name: &str) -> Option<&'static str> {
    Some(match name {
        "ss" => "ß",
        "o" => "ø",
        "O" => "Ø",
        "ae" => "æ",
        "AE" => "Æ",
        "oe" => "œ",
        "OE" => "Œ",
        "aa" => "å",
        "AA" => "Å",
        "l" => "ł",
        "L" => "Ł",
        "i" => "ı",
        "j" => "ȷ",
        "dh" => "ð",
        "DH" => "Ð",
        "th" => "þ",
        "TH" => "Þ",
        "ng" => "ŋ",
        "NG" => "Ŋ",
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" => "ε",
        "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "vartheta" => "ϑ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "pi" => "π",
        "varpi" => "ϖ",
        "rho" => "ρ",
        "varrho" => "ϱ",
        "sigma" => "σ",
        "varsigma" => "ς",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" => "φ",
        "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",
        "textendash" => "–",
        "textemdash" => "—",
        "textquoteright" => "’",
        "textquoteleft" => "‘",
        "textquotedblleft" => "“",
        "textquotedblright" => "”",
        "textregistered" => "®",
        "texttrademark" => "™",
        "copyright" => "©",
        "textcopyright" => "©",
        "textdegree" => "°",
        "degree" => "°",
        "pm" => "±",
        "mp" => "∓",
        "times" => "×",
        "cdot" => "·",
        "sim" => "~",
        "approx" => "≈",
        "le" => "≤",
        "leq" => "≤",
        "ge" => "≥",
        "geq" => "≥",
        "neq" => "≠",
        "ne" => "≠",
        "infty" => "∞",
        "rightarrow" => "→",
        "to" => "→",
        "leftarrow" => "←",
        "textasciitilde" => "~",
        "textbackslash" => " ",
        "textless" => "<",
        "textgreater" => ">",
        "textbar" => "|",
        "textunderscore" => "_",
        "dots" => "…",
        "ldots" => "…",
        "textellipsis" => "…",
        "S" => "§",
        "P" => "¶",
        "dag" => "†",
        "ddag" => "‡",
        "euro" => "€",
        "pounds" => "£",
        "textmu" => "µ",
        "micro" => "µ",
        "ell" => "ℓ",
        "partial" => "∂",
        "nabla" => "∇",
        "LaTeX" => "LaTeX",
        "TeX" => "TeX",
        "BibTeX" => "BibTeX",
        "%" => "%",
        _ => return None,
    })
}

fn starts_with(s: &[char], k: usize, pat: &str) -> bool {
    let mut i = k;
    for p in pat.chars() {
        if i >= s.len() || s[i] != p {
            return false;
        }
        i += 1;
    }
    true
}

fn is_tex_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

/// s[k] == '{': (content, index after the matching '}').
fn read_group(s: &[char], k: usize) -> (&[char], usize) {
    let mut depth: i64 = 0;
    let n = s.len();
    let mut j = k;
    while j < n {
        let c = s[j];
        if c == '\\' {
            j += 2;
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return (&s[k + 1..j], j + 1);
            }
        }
        j += 1;
    }
    (&s[(k + 1).min(n)..], n)
}

fn read_arg(s: &[char], mut k: usize) -> (&[char], usize) {
    let n = s.len();
    while k < n && is_tex_space(s[k]) {
        k += 1;
    }
    if k >= n {
        return (&s[n..], k);
    }
    if s[k] == '{' {
        return read_group(s, k);
    }
    if s[k] == '\\' && k + 1 < n {
        let mut j = k + 1;
        if is_ascii_letter(s[j]) {
            while j < n && is_ascii_letter(s[j]) {
                j += 1;
            }
            return (&s[k..j], j);
        }
        return (&s[k..k + 2], k + 2);
    }
    (&s[k..k + 1], k + 1)
}

fn apply_accent(base: &str, mark: &str, out: &mut String) {
    let mut it = base.chars();
    let first = match it.next() {
        None => return,
        Some(c) => c,
    };
    let first = match first {
        'ı' => 'i',
        'ȷ' => 'j',
        c => c,
    };
    out.push(first);
    out.push_str(mark);
    out.extend(it);
}

fn latex_inner(s: &[char]) -> String {
    let mut out = String::new();
    let n = s.len();
    let mut i = 0usize;
    while i < n {
        let c = s[i];
        if c == '\\' {
            if i + 1 >= n {
                i += 1;
                continue;
            }
            let d = s[i + 1];
            if is_ascii_letter(d) {
                let mut j = i + 1;
                while j < n && is_ascii_letter(s[j]) {
                    j += 1;
                }
                let name: String = s[i + 1..j].iter().collect();
                let mut k = j;
                while k < n && is_tex_space(s[k]) {
                    k += 1;
                }
                let skipped_space = k > j;
                if let Some(mark) = accent_word(&name) {
                    let (arg, k2) = read_arg(s, k);
                    apply_accent(&latex_inner(arg), mark, &mut out);
                    i = k2;
                    continue;
                }
                if let Some(sym) = symbol(&name) {
                    out.push_str(sym);
                    if starts_with(s, k, "{}") {
                        k += 2;
                    } else if skipped_space {
                        out.push(' ');
                    }
                    i = k;
                    continue;
                }
                if drop_arg(&name) {
                    if k < n && s[k] == '{' {
                        let (_, k2) = read_group(s, k);
                        k = k2;
                        if name == "href" && k < n && s[k] == '{' {
                            let (content, k3) = read_group(s, k);
                            k = k3;
                            out.push_str(&latex_inner(content));
                        }
                    }
                    i = k;
                    continue;
                }
                if skipped_space && (k >= n || s[k] != '{') {
                    out.push(' ');
                }
                i = k;
                continue;
            }
            if let Some(mark) = accent_punct(d) {
                let (arg, k2) = read_arg(s, i + 2);
                apply_accent(&latex_inner(arg), mark, &mut out);
                i = k2;
                continue;
            }
            if let Some(e) = escape(d) {
                out.push_str(e);
                i += 2;
                continue;
            }
            i += 2;
            continue;
        }
        if c == '{' || c == '}' || c == '$' || c == '^' || c == '_' {
            i += 1;
            continue;
        }
        if c == '~' {
            out.push(' ');
            i += 1;
            continue;
        }
        if starts_with(s, i, "---") {
            out.push('—');
            i += 3;
            continue;
        }
        if starts_with(s, i, "--") {
            out.push('–');
            i += 2;
            continue;
        }
        if starts_with(s, i, "``") || starts_with(s, i, "''") {
            out.push('"');
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

pub fn latex_to_text(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    normalize(&collapse_ws(&latex_inner(&c)), Form::Nfc)
}
