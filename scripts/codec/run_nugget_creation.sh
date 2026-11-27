for f in codec/nugget_docs/*.json; do
  python nuggetize/single_create.py \
    --input "$f" \
    --output codec/nuggets \
    --model gpt-4o \
    --batch_size 25 --batch_delay 52
done