fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = flux_warp::Args::parse();
    cli.mach()
}
