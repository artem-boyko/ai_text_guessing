use pyo3::prelude::*;

#[pymodule]
mod text_validator {
    use pyo3::prelude::*;

    const UK_LETTERS: &str = "йцукенгшщзхїфівапролджєячсмитьбюґ";
    const MIN_LENGTH: usize = 100;
    const MIN_WORDS: usize = 20;

    #[pyfunction]
    fn is_valid_uk(text: &str) -> (bool, String) {
        let len_symbols = text.trim().chars().count();

        if MIN_LENGTH > len_symbols {
            return (false, String::from("Ваш текст має містити щонайменше 100 символів"));
        }

        let words_count = text.split_whitespace().count();

        if words_count < MIN_WORDS {
            return (false, String::from("Ваш текст має містити щонайменше 20 слів"));
        }

        for c in text.chars() {
            if matches!(c, '\u{00A0}' | '\u{202F}') {
                return (false, String::from("0"));
            }
            for lc in c.to_lowercase() {
                if lc.is_alphabetic() && !UK_LETTERS.contains(lc) {
                    return (false, String::from("Ваш текст має бути написаний українською мовою"));
                }
            }
        }

        (true, String::from("ОК"))
    }

    #[pyfunction]
    fn is_valid_en(text: &str) -> (bool, String) {
        let len_symbols = text.trim().chars().count();

        if MIN_LENGTH > len_symbols {
            return (false, String::from("Your text must contain at least 100 characters"));
        }

        let words_count = text.split_whitespace().count();

        if words_count < MIN_WORDS {
            return (false, String::from("Your text must contain at least 20 words"));
        }

        for c in text.chars() {
            if matches!(c, '\u{00A0}' | '\u{202F}') {
                return (false, String::from("0"));
            }

            if c.is_alphabetic() && !c.is_ascii_alphabetic() {
                return (false, String::from("Your text must be written in English"));
            }
        }

        (true, String::from("OK"))
    }

    #[pyfunction]
    fn is_valid_file(data: &[u8], lang: &str) -> (bool, String) {
        let (validate, encoding_error): (fn(&str) -> (bool, String), &str) = match lang {
            "uk" => (is_valid_uk, "Файл має бути в кодуванні UTF-8"),
            "en" => (is_valid_en, "The file must be encoded in UTF-8"),
            _ => return (false, "Непідтримувана мова / Unsupported language".to_owned()),
        };

        let text = match std::str::from_utf8(data) {
            Ok(text) => text.strip_prefix('\u{feff}').unwrap_or(text),
            Err(_) => return (false, encoding_error.to_owned()),
        };

        let (valid, message) = validate(text);
        if !valid {
            return (false, message);
        }

        (true, text.to_owned())
    }
}
