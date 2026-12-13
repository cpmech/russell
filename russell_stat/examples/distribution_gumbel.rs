use russell_stat::*;

fn main() -> Result<(), StrError> {
    // generate samples
    let mut rng = get_rng();
    let dist = DistributionGumbel::new(0.5, 2.0)?;
    let nsamples = 10_000;
    let mut data = vec![0.0; nsamples];
    for i in 0..nsamples {
        data[i] = dist.sample(&mut rng);
    }
    println!("{}", Statistics::new(&data));

    // text-plot
    let stations = (0..20).map(|i| -5.0 + (i as f64)).collect::<Vec<f64>>();
    let mut hist = Histogram::new(&stations)?;
    hist.set_bar_char('#').set_bar_max_len(40);
    hist.count(&data);
    println!("{}", hist);
    Ok(())
}

/* Sample output

min = -3.91138706139992
max = 21.69484058216929
mean = 1.644779458763254
std_dev = 2.5939889317600953

[-5, -4) |    0
[-4, -3) |   32
[-3, -2) |  252 #####
[-2, -1) |  944 ####################
[-1,  0) | 1587 ###################################
[ 0,  1) | 1799 ########################################
[ 1,  2) | 1648 ####################################
[ 2,  3) | 1255 ###########################
[ 3,  4) |  924 ####################
[ 4,  5) |  593 #############
[ 5,  6) |  352 #######
[ 6,  7) |  211 ####
[ 7,  8) |  163 ###
[ 8,  9) |   82 #
[ 9, 10) |   63 #
[10, 11) |   37
[11, 12) |   21
[12, 13) |   10
[13, 14) |   11
     sum = 9984
*/
