use ndarray::Array2;
use ort::session::Session;
use ort::value::TensorRef;
use clap::Parser;

/// Iris species classifier — runs inference on a single sample
#[derive(Parser)]
struct Args {
    /// Path to the ONNX model file
    #[arg(long, default_value = "iris.onnx")]
    model: String,

    /// Comma-separated input features: sepal_length,sepal_width,petal_length,petal_width
    #[arg(long)]
    input: String,

    /// Scaler mean values (comma-separated, from Python export)
    #[arg(long, default_value = "5.843,3.057,3.758,1.199")]
    mean: String,

    /// Scaler std values (comma-separated, from Python export)
    #[arg(long, default_value = "0.828,0.436,1.765,0.762")]
    std: String,
}

fn parse_floats(s: &str) -> Vec<f32> {
    s.split(',')
        .map(|x| x.trim().parse::<f32>().expect("invalid float"))
        .collect()
}

fn main() -> ort::Result<()> {
    let args = Args::parse();

    // parse inputs
    let raw = parse_floats(&args.input);
    let mean = parse_floats(&args.mean);
    let std  = parse_floats(&args.std);

    assert_eq!(raw.len(), 4, "expected exactly 4 input features");

    // normalize
    let normalized: Vec<f32> = raw.iter()
        .zip(mean.iter().zip(std.iter()))
        .map(|(x, (m, s))| (x - m) / s)
        .collect();

    // build tensor
    let input = Array2::from_shape_vec((1, 4), normalized)
        .expect("shape mismatch");

    // load model
    let mut session = Session::builder()?
        .commit_from_file(&args.model)?;

    // infer + time
    let start = std::time::Instant::now();

    let outputs = session.run(
        ort::inputs!["input" => TensorRef::from_array_view(&input)?]
    )?;

    let elapsed = start.elapsed();

    // extract
    let logits = outputs["output"].try_extract_array::<f32>()?;
    let logits_slice = logits.as_slice().unwrap();

    let pred = logits_slice
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap();

    let class_names = ["setosa", "versicolor", "virginica"];

    // pretty output
    println!("\n🌸 Iris Classifier");
    println!("─────────────────────────────");
    println!("input:      {:?}", raw);
    println!("logits:     {:?}", logits_slice);
    println!("prediction: {} (class {})", class_names[pred], pred);
    println!("latency:    {:?}\n", elapsed);

    Ok(())
}