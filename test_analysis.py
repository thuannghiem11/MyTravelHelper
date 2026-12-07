"""Chạy:  python test_analysis.py   (lần đầu nạp model nên hơi lâu)"""
import analysis
import samples

print("=" * 70, "\nREVIEWS\n" + "=" * 70)
ok = 0
for expected, text in samples.REVIEWS:
    r = analysis.analyze_review(text)               # tự nhận diện loại địa điểm
    ok += r["place_type"] == expected
    print(f"\n> {text}")
    print(f"  place_type: {r['place_type']} (kỳ vọng {expected}), sentiment tổng (theo aspect): {r['sentiment']['label']} | model trên cả đoạn: {r['sentiment_text']['label']} {r['sentiment_text']['score']:.2f}")
    for row in r["aspect_rows"]:
        s = (row["sentiment"]["label"] + ("?" if row["sentiment"]["uncertain"] else "")) if row["sentiment"] else "-"
        print(f"    [{row['aspect'] or 'no aspect':14s}] {s:9s} | {row['text']}")
    print("  topics:", [(t, round(s, 2)) for t, s in r["topics"]])
print(f"\nNhận diện loại địa điểm đúng: {ok}/{len(samples.REVIEWS)}")

print("\n" + "=" * 70, "\nREQUESTS\n" + "=" * 70)
ok = 0
for expected, text in samples.REQUESTS:
    r = analysis.analyze_request(text)
    ok += r["intent"] == expected
    ents = [(e["text"], e["type"]) for e in r["entities"]]
    print(f"\n> {text}\n  intent: {r['intent']} {r['intent_score']:.2f} (kỳ vọng {expected}), entities: {ents}")
print(f"\nNhận diện intent đúng: {ok}/{len(samples.REQUESTS)}")