"""Generate a fully synthetic customer/property dataset for portfolio demonstration."""
import numpy as np
import pandas as pd

SEED = 20261130
N_CUSTOMERS = 18_000
EXTRA_RECORDS = 2_000

def generate_dataset():
    rng = np.random.default_rng(SEED)
    ids = np.arange(100_000, 100_000 + N_CUSTOMERS)
    record_customer = np.concatenate([ids, rng.choice(ids, size=EXTRA_RECORDS, replace=True)])
    rng.shuffle(record_customer)
    n = len(record_customer)

    def customer_map(values):
        return dict(zip(ids, values))

    customer_type = customer_map(rng.choice(["Private", "Business"], N_CUSTOMERS, p=[0.92, 0.08]))
    phases = customer_map(rng.choice(["1F", "3F"], N_CUSTOMERS, p=[0.51, 0.49]))
    consent = customer_map(rng.choice(["Jā", "Nē"], N_CUSTOMERS, p=[0.57, 0.43]))
    email = customer_map(rng.choice(["Jā", "Nē"], N_CUSTOMERS, p=[0.72, 0.28]))
    phone = customer_map(rng.choice(["Jā", "Nē"], N_CUSTOMERS, p=[0.70, 0.30]))
    property_type = customer_map(rng.choice(
        ["dzīvoklis", "privātmāja", "dzīvokļu māja", "vasarnīca"],
        N_CUSTOMERS, p=[0.36, 0.42, 0.12, 0.10]
    ))

    consent_values, email_values, phone_values = [], [], []
    for customer_id in record_customer:
        c = consent[customer_id]
        if rng.random() < 0.025:
            c = "Nē" if c == "Jā" else "Jā"
        consent_values.append(c)
        e = email[customer_id]
        if rng.random() < 0.02:
            e = "Nē" if e == "Jā" else "Jā"
        email_values.append(e)
        p = phone[customer_id]
        if rng.random() < 0.02:
            p = "Nē" if p == "Jā" else "Jā"
        phone_values.append(p)

    df = pd.DataFrame({
        "Klienta id": record_customer,
        "Klienta tips": [customer_type[x] for x in record_customer],
        "Kredītreitings": rng.choice([100, 200, 300, 400, 500], n, p=[0.12, 0.18, 0.25, 0.25, 0.20]),
        "Aktīvs objekts": rng.choice(["Jā", "Nē"], n, p=[0.91, 0.09]),
        "Objekta patēriņš, kwh/m": np.round(rng.lognormal(mean=6.5, sigma=0.8, size=n), 1),
        "Objekta adrese": rng.choice(
            ["Region A", "Region B", "Region C", "Region D", "Region E", "Region F"], n
        ),
        "Objekta veids": [property_type[x] for x in record_customer],
        "Fāžu skaits": [phases[x] for x in record_customer],
        "Klients piekrīt saņemt reklāmas": consent_values,
        "Klientam norādīts e-pasts saziņai": email_values,
        "Klientam ir norādīts telefona numurs saziņai": phone_values,
        "Pašapkalpošanās portāla lietotājs": rng.choice(["Jā", "Nē"], n, p=[0.63, 0.37]),
    })

    missing_idx = rng.choice(n, size=12, replace=False)
    df.loc[missing_idx, "Objekta patēriņš, kwh/m"] = np.nan
    remaining = np.setdiff1d(np.arange(n), missing_idx)
    negative_idx = rng.choice(remaining, size=110, replace=False)
    df.loc[negative_idx, "Objekta patēriņš, kwh/m"] *= -1
    remaining = np.setdiff1d(remaining, negative_idx)
    zero_idx = rng.choice(remaining, size=35, replace=False)
    df.loc[zero_idx, "Objekta patēriņš, kwh/m"] = 0
    return df

if __name__ == "__main__":
    data = generate_dataset()
    data.to_csv("data/synthetic_customer_data.csv", index=False)
    print(f"Generated {len(data):,} synthetic records.")
