//! The one token (environment variable, no password, no user): a request is let in only when its bearer token equals it.

/// Compares without stopping at the first difference, so the time does not tell how much of a guess was right. The length is part of the
/// comparison (a shorter or longer guess differs), and the loop runs over the longer of the two.
pub fn same(given: &[u8], want: &[u8]) -> bool {
    let n = given.len().max(want.len());
    let mut diff = given.len() ^ want.len();
    for i in 0..n {
        let a = given.get(i).copied().unwrap_or(0);
        let b = want.get(i).copied().unwrap_or(0);
        diff |= usize::from(a ^ b);
    }
    diff == 0
}

/// The token of an `Authorization: Bearer <token>` header value.
pub fn bearer(header: &str) -> Option<&str> {
    let (scheme, rest) = header.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then_some(rest.trim())
}

/// The shortest token the server accepts: a random one of 32 characters or more (`openssl rand -hex 32`).
pub const MIN_TOKEN: usize = 32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_and_unequal() {
        assert!(same(b"abcdef", b"abcdef"));
        assert!(!same(b"abcdeg", b"abcdef"));
        assert!(!same(b"abcde", b"abcdef"));
        assert!(!same(b"abcdefg", b"abcdef"));
        assert!(!same(b"", b"abcdef"));
        assert!(same(b"", b""));
        // a guess with a zero tail must not equal the shorter token
        assert!(!same(b"abc\0\0\0", b"abc"));
    }

    #[test]
    fn header() {
        assert_eq!(bearer("Bearer xyz"), Some("xyz"));
        assert_eq!(bearer("bearer  xyz "), Some("xyz"));
        assert_eq!(bearer("Basic xyz"), None);
        assert_eq!(bearer("xyz"), None);
    }
}
