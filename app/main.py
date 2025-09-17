import pandas as pd

def main():
    print("Unified Data Platform is ready!")
    # Small test with pandas
    df = pd.DataFrame({
        "Ocean": ["Pacific", "Atlantic", "Indian"],
        "Avg Depth (m)": [3970, 3646, 3741]
    })
    print("\nSample Data:")
    print(df)

if __name__ == "__main__":
    main()
