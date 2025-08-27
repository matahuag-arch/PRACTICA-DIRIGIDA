import argparse
import numpy as np
import pandas as pd

def make_dataset(n:int=100, seed:int=42):
    rng = np.random.default_rng(seed)
    def block(mu, sigma, size):
        return rng.normal(mu, sigma, size)

    ignea = pd.DataFrame({
        "SiO2_pct": block(65, 5, n),
        "FeO_pct": block(6, 2, n),
        "MgO_pct": block(5, 1, n),
        "Density": block(2.9, 0.1, n),
        "Porosity": block(2, 1, n),
        "Rock_Type": "Ignea"
    })
    sedimentaria = pd.DataFrame({
        "SiO2_pct": block(55, 7, n),
        "FeO_pct": block(4, 1.5, n),
        "MgO_pct": block(2, 0.5, n),
        "Density": block(2.5, 0.1, n),
        "Porosity": block(15, 3, n),
        "Rock_Type": "Sedimentaria"
    })
    metamorfica = pd.DataFrame({
        "SiO2_pct": block(60, 6, n),
        "FeO_pct": block(5, 2, n),
        "MgO_pct": block(3, 1, n),
        "Density": block(3.0, 0.15, n),
        "Porosity": block(1, 0.5, n),
        "Rock_Type": "Metamorfica"
    })
    df = pd.concat([ignea, sedimentaria, metamorfica], ignore_index=True)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="data/geological_dataset.csv")
    args = ap.parse_args()

    df = make_dataset(args.n_per_class, args.seed)
    out_path = args.out
    df.to_csv(out_path, index=False)
    print(f"Saved dataset to {out_path} with shape {df.shape}")

if __name__ == "__main__":
    main()
