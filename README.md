# facerater

Local face-rating CLI and TUI. Runs entirely on your machine using local ONNX models.

## Requirements

Linux and Python 3.10–3.14.

## Quick start

```bash
git clone https://github.com/CodecNomad/facerater.git
cd facerater
./scripts/setup.sh
./scripts/run.sh
```

`setup.sh` installs `uv`, Python dependencies, system libraries, and the models. Re-running it is safe.

## Usage

```bash
./scripts/run.sh                                    # interactive TUI
./scripts/run.sh rate --front photo.jpg --annotate  # rate + poster
./scripts/run.sh rate --front photo.jpg --json      # JSON output
./scripts/run.sh check photo.jpg                    # photo quality check
./scripts/run.sh model fetch                        # fetch/update models
```

TUI keys: `Up/Down` move, `Enter` select, `n` toggle notes, `b` back, `q` quit.

## How it works

Five local ONNX attractiveness models produce a percentile compared with the FFHQ
reference distribution. The displayed score is `percentile / 10`, from 0 to 10.
Photos are processed locally and never uploaded.

Model weights are downloaded from
[`Alex01837178373/fbp-distilled-onnx`](https://huggingface.co/Alex01837178373/fbp-distilled-onnx)
(MIT).

## Disclaimer

This software is provided "as is", without warranty of any kind. Ratings are automated
model outputs, not objective, medical, psychological, or professional advice. Use at
your own risk; the authors are not liable for any decisions or damages arising from use.

## License

MIT. See [`LICENSE`](LICENSE).
