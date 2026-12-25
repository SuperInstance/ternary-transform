use ternary_transform::*;
use Ternary::{Neg, Pos, Zero};

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{a:?} {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-9, "{a:?} != {b:?}");
    }
}

/// Every level count and length, including odd ones.
#[test]
fn wavelet_inverse_undoes_forward() {
    for n in 0..40usize {
        for levels in 0..7 {
            let w = TernaryWavelet::new(levels);
            let x: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
            close(&w.inverse(&w.forward(&x)), &x);
            close(&w.denoise(&x, 0.0), &x);
        }
    }
}

#[test]
fn energy_counts_only_detail_coefficients() {
    // n=3: one pair and one value carried over
    let w = TernaryWavelet::new(1);
    close(&w.energy_per_level(&w.forward(&[1.0, 1.0, 9.0])), &[0.0]);
    close(&w.denoise(&[1.0, 1.0, 0.5], 1.0), &[1.0, 1.0, 0.5]);
}

#[test]
fn denoise_with_nan_threshold_does_not_pass_data_through() {
    let w = TernaryWavelet::new(1);
    assert!(w.denoise(&[1.0, 0.0], f64::NAN).iter().all(|v| v.is_nan()));
}

fn all_signals(n: usize) -> impl Iterator<Item = Vec<Ternary>> {
    (0..3usize.pow(n as u32)).map(move |mut c| {
        (0..n)
            .map(|_| {
                let t = Ternary::values()[c % 3];
                c /= 3;
                t
            })
            .collect()
    })
}

#[test]
fn fourier_reconstructs_all_short_signals() {
    for n in 1..=7usize {
        for x in all_signals(n) {
            let values: Vec<f64> = x.iter().map(|t| t.to_f64()).collect();
            let mean = values.iter().sum::<f64>() / n as f64;
            // all harmonics up to n/2 give the signal less its mean
            let f = TernaryFourier::new(n / 2);
            let centred: Vec<f64> = values.iter().map(|v| v - mean).collect();
            close(&f.reconstruct(&f.transform(&x), n), &centred);
            // with harmonic n (the mean) and beyond, exactly
            for k in [n, 2 * n + 1] {
                let f = TernaryFourier::new(k);
                close(&f.reconstruct(&f.transform(&x), n), &values);
            }
        }
    }
}

#[test]
fn fourier_of_nothing_is_zero() {
    let f = TernaryFourier::new(2);
    close(&f.transform(&[]), &[0.0; 4]);
}

#[test]
fn random_features_approximate_the_unit_rbf_kernel() {
    let rf = RandomFeatures::new(20_000, 3, 42);
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, -1.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [0.3, -0.2, 0.1],
    ];
    for a in &pts {
        for b in &pts {
            let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            let got = rf.kernel_approx(a, b);
            assert!((got - (-d / 2.0).exp()).abs() < 0.03, "{a:?} {b:?} {got}");
        }
    }
}

#[test]
fn different_lengths_are_not_identical() {
    let k = TernaryKernel::new(1.0);
    let s = TernaryRBFSimilarity::new(1.0);
    let (a, b) = (vec![Pos], vec![Pos, Neg]);
    assert_eq!(k.matching(&a, &b), k.matching(&b, &a));
    assert_eq!(k.matching(&a, &b), 0.5);
    assert_eq!(k.agreement(&a, &b), 0.5);
    assert_eq!(s.hamming_distance(&a, &b), 1);
    assert_eq!(s.weighted_distance(&a, &b), 1.0);
    assert!(k.rbf(&a, &b) < 1.0);
    let data = vec![vec![], vec![Pos, Pos]];
    assert_eq!(s.knn(&[Pos, Pos], &data, 1)[0].0, 1);
}

#[test]
fn bad_parameters_do_not_panic_or_invent_similarity() {
    let x = vec![Zero, Pos];
    let data = vec![x.clone(), vec![Neg, Pos]];
    assert_eq!(TernaryKernel::new(0.0).rbf(&x, &x), 1.0);
    assert!(TernaryKernel::new(f64::NAN).rbf(&x, &x).is_nan());
    assert!(TernaryRBFSimilarity::new(f64::NAN)
        .similarity(&x, &x)
        .is_nan());
    assert!(TernaryRBFSimilarity::new(f64::NAN)
        .knn(&x, &data, 2)
        .is_empty());
    let inf = TernaryRBFSimilarity::new(f64::INFINITY);
    assert_eq!(inf.knn(&x, &data, 2), vec![(0, 1.0), (1, 0.0)]);
}
