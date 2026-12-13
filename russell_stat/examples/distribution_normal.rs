use russell_stat::*;

fn main() -> Result<(), StrError> {
    // generate samples
    let mut rng = get_rng();
    let dist = DistributionNormal::new(0.0, 1.0)?;
    let nsamples = 10_000;
    let mut data = vec![0.0; nsamples];
    for i in 0..nsamples {
        data[i] = dist.sample(&mut rng);
    }
    println!("{}", Statistics::new(&data));

    // text-plot
    let stations = (0..20).map(|i| -4.0 + (i as f64) * 0.5).collect::<Vec<f64>>();
    let mut hist = Histogram::new(&stations)?;
    hist.set_bar_char('🍕').set_bar_max_len(30);
    hist.count(&data);
    println!("{:.2}", hist);
    Ok(())
}

/* Sample output

min = -3.8538260734107066
max = 3.7568997538817794
mean = -0.014782662982345955
std_dev = 0.99774360666139

[-4.00, -3.50) |    2
[-3.50, -3.00) |   11
[-3.00, -2.50) |   51
[-2.50, -2.00) |  163 🍕🍕
[-2.00, -1.50) |  451 🍕🍕🍕🍕🍕🍕
[-1.50, -1.00) |  932 🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕
[-1.00, -0.50) | 1512 🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕
[-0.50,  0.00) | 1961 🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕
[ 0.00,  0.50) | 1878 🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕
[ 0.50,  1.00) | 1507 🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕
[ 1.00,  1.50) |  908 🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕🍕
[ 1.50,  2.00) |  408 🍕🍕🍕🍕🍕🍕
[ 2.00,  2.50) |  152 🍕🍕
[ 2.50,  3.00) |   47
[ 3.00,  3.50) |   13
[ 3.50,  4.00) |    4
[ 4.00,  4.50) |    0
[ 4.50,  5.00) |    0
[ 5.00,  5.50) |    0
          sum = 10000
*/
