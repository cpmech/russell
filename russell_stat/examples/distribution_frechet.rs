use russell_stat::*;

fn main() -> Result<(), StrError> {
    // generate samples
    let mut rng = get_rng();
    let dist = DistributionFrechet::new(0.0, 1.0, 1.0)?;
    let nsamples = 10_000;
    let mut data = vec![0.0; nsamples];
    for i in 0..nsamples {
        data[i] = dist.sample(&mut rng);
    }
    println!("{}", Statistics::new(&data));

    // text-plot
    let stations = (0..20).map(|i| (i as f64) * 0.5).collect::<Vec<f64>>();
    let mut hist = Histogram::new(&stations)?;
    hist.count(&data);
    println!("{}", hist);
    Ok(())
}

/* Sample output

min = 0.09116168703854607
max = 47445.16961495445
mean = 13.394184800333093
std_dev = 483.36672420301466

[  0, 0.5) | 1354 🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦
[0.5,   1) | 2371 🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦
[  1, 1.5) | 1493 🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦
[1.5,   2) |  880 🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦🟦
[  2, 2.5) |  593 🟦🟦🟦🟦🟦🟦🟦
[2.5,   3) |  468 🟦🟦🟦🟦🟦
[  3, 3.5) |  381 🟦🟦🟦🟦
[3.5,   4) |  269 🟦🟦🟦
[  4, 4.5) |  221 🟦🟦
[4.5,   5) |  181 🟦🟦
[  5, 5.5) |  141 🟦
[5.5,   6) |  114 🟦
[  6, 6.5) |  115 🟦
[6.5,   7) |   92 🟦
[  7, 7.5) |   77
[7.5,   8) |   67
[  8, 8.5) |   68
[8.5,   9) |   51
[  9, 9.5) |   56
       sum = 8992
*/
