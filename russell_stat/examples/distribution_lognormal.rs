use russell_stat::*;

fn main() -> Result<(), StrError> {
    // generate samples
    let mut rng = get_rng();
    let dist = DistributionLognormal::new(0.0, 0.25)?;
    let nsamples = 10_000;
    let mut data = vec![0.0; nsamples];
    for i in 0..nsamples {
        data[i] = dist.sample(&mut rng);
    }
    println!("{}", Statistics::new(&data));

    // text-plot
    let stations = (0..25).map(|i| (i as f64) * 0.1).collect::<Vec<f64>>();
    let mut hist = Histogram::new(&stations)?;
    hist.set_bar_char('✨').set_bar_max_len(30);
    hist.count(&data);
    println!("{:.2}", hist);
    Ok(())
}

/* Sample output

min = 0.33852960914261443
max = 2.4330053396464923
mean = 1.0301827804522683
std_dev = 0.2590204833221625

[0.00, 0.10) |    0
[0.10, 0.20) |    0
[0.20, 0.30) |    0
[0.30, 0.40) |    2
[0.40, 0.50) |   27
[0.50, 0.60) |  169 ✨✨✨
[0.60, 0.70) |  559 ✨✨✨✨✨✨✨✨✨✨
[0.70, 0.80) | 1084 ✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨
[0.80, 0.90) | 1528 ✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨
[0.90, 1.00) | 1630 ✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨
[1.00, 1.10) | 1557 ✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨
[1.10, 1.20) | 1152 ✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨
[1.20, 1.30) |  838 ✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨
[1.30, 1.40) |  584 ✨✨✨✨✨✨✨✨✨✨
[1.40, 1.50) |  359 ✨✨✨✨✨✨
[1.50, 1.60) |  216 ✨✨✨
[1.60, 1.70) |  132 ✨✨
[1.70, 1.80) |   73 ✨
[1.80, 1.90) |   47
[1.90, 2.00) |   24
[2.00, 2.10) |   10
[2.10, 2.20) |    4
[2.20, 2.30) |    3
[2.30, 2.40) |    1
         sum = 9999
*/
