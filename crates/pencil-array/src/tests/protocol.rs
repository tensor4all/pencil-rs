use std::collections::BTreeSet;

pub(crate) type ProtocolPin = (u64, u64, &'static [(&'static str, u64, u64)]);

macro_rules! pin_protocol {
    ($schema:literal; $($operation:ident = $value:expr),+ $(,)?) => {
        pub(crate) const PROTOCOL_PIN: crate::protocol_tests::ProtocolPin = (
            DESCRIPTOR_SCHEMA,
            $schema,
            &[$((stringify!($operation), $operation, $value)),+],
        );
    };
}
pub(crate) use pin_protocol;

fn declared_operations(source: &str) -> BTreeSet<&str> {
    source
        .lines()
        .filter_map(|line| {
            let line = line.trim_start();
            let declaration = match line.strip_prefix("const ") {
                Some(declaration) => declaration,
                None if line.starts_with("pub ") || line.starts_with("pub(") => {
                    line.split_once(" const ")?.1
                }
                None => return None,
            };
            let (name, _) = declaration.split_once(':')?;
            ((name.starts_with("OP_") || name.starts_with("OPERATION_"))
                && name != "OPERATION_NAMESPACE")
                .then_some(name)
        })
        .collect()
}

#[test]
fn fixed_header_wire_identifiers_are_pinned() {
    assert_eq!(crate::preflight::HEADER_WORDS, 5);
    assert_eq!(2 * crate::preflight::HEADER_WORDS, 10);

    let protocols = [
        (
            include_str!("../transpose.rs"),
            crate::transpose::PROTOCOL_PIN,
        ),
        (
            include_str!("../spatial_remap.rs"),
            crate::spatial_remap::PROTOCOL_PIN,
        ),
        (
            include_str!("../collectives.rs"),
            crate::collectives::PROTOCOL_PIN,
        ),
    ];
    let mut used = BTreeSet::new();
    for (source, (schema, expected_schema, operations)) in protocols {
        assert_eq!(schema, expected_schema, "fixed header schema changed");
        assert_eq!(
            declared_operations(source),
            operations.iter().map(|&(name, _, _)| name).collect(),
            "fixed header operation declarations changed for schema {schema}",
        );
        for &(name, operation, expected) in operations {
            assert_eq!(operation, expected, "fixed header operation {name} changed");
            assert!(
                used.insert((schema, operation)),
                "duplicate header pair for {name}"
            );
        }
    }
}
