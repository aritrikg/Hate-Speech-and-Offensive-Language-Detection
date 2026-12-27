# Hate speech and offensive language detection

## Setup
    pip install -r requirements.txt     # use a CUDA build of torch for GPU
Download the dataset into code/:
https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv

## Run (from inside code/)
    python baselines.py     # TF-IDF and majority baselines
    python experiments.py   # ablations, learning curve, agreement, figures
    python train_bert.py    # BERT, 5 seeds; writes ../paper/results.tex (not yet test-run)

## Build the paper (from inside paper/, run twice; needs IEEEtran)
    pdflatex paper_no_tbd.tex   # only existing results
    pdflatex paper.tex          # includes BERT rows; TBD until results.tex exists

## Not included
The original TensorFlow notebook and Tor link-collector from the thesis
(Appendices A-D). The initial BERT training table comes from that notebook.
