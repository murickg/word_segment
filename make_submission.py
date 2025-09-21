import argparse
import pandas as pd
from segmenter import WordSegmenter

def format_positions(pos):
    return "[" + ", ".join(str(int(p)) for p in pos) + "]"

def read_id_text_file(path, encoding_try=("utf-8-sig", "utf-8", "cp1251")):
    # читаем строки и делим только по первой запятой, так как текст может содержать запятые
    for enc in encoding_try:
        try:
            rows = []
            with open(path, "r", encoding=enc) as f:
                first = True
                for line in f:
                    line = line.rstrip("\n\r")
                    if first:
                        first = False
                        continue
                    if not line:
                        continue
                    # делим только по первой запятой
                    parts = line.split(",", 1)
                    if len(parts) != 2:
                        # строка без запятой — пропускаем/логируем
                        continue
                    id_str, text = parts[0].strip(), parts[1].strip()
                    rows.append((int(id_str), text))
            return pd.DataFrame(rows, columns=["id", "text_no_spaces"])
        except Exception:
            continue
    raise RuntimeError("Не удалось прочитать файл ни в одной из кодировок")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="dataset_*.txt")
    ap.add_argument("--output", required=True, help="submission.csv")
    ap.add_argument("--max_token_len", type=int, default=32)
    ap.add_argument("--unknown_penalty", type=float, default=1.75)
    args = ap.parse_args()

    df = read_id_text_file(args.input)

    ws = WordSegmenter(max_token_len=args.max_token_len,
                       unknown_penalty_per_char=args.unknown_penalty)

    preds = []
    for s in df["text_no_spaces"].astype(str):
        seg = ws.segment(s)
        preds.append(format_positions(seg.space_positions))

    out = df.copy()
    out["predicted_positions"] = pd.Series(preds, dtype="string")
    out.to_csv(args.output, index=False)
    print(f"Saved: {args.output}  (rows={len(out)})")

if __name__ == "__main__":
    main()
