pub(crate) fn resolve_axes<const N: usize>(axes: &[isize]) -> (Vec<usize>, [bool; N]) {
    let listed: Vec<usize> = if axes.is_empty() {
        (0..N).collect()
    } else {
        axes.iter()
            .map(|&axis| {
                let resolved = if axis < 0 { N as isize + axis } else { axis };
                usize::try_from(resolved).expect("axis is non-negative")
            })
            .collect()
    };
    let mut mask = [false; N];
    for &axis in &listed {
        mask[axis] = true;
    }
    (listed, mask)
}
