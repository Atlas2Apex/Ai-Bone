# Bone Fracture Detection — YOLOv8 + Flask

A simple web app: upload an X-ray, run it through your trained YOLOv8
`best.pt` model, and view the annotated result with bounding boxes.

## Setup

1. Place your trained `best.pt` weights file in this folder (next to `app.py`).
2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Run the app:

   ```bash
   python app.py
   ```

4. Open **http://127.0.0.1:5000** in your browser.

## Notes

- `static/uploads/` stores the original images you upload.
- `static/results/<request-id>/` stores each annotated output image, in its
  own folder so concurrent requests never overwrite one another.
- The confidence threshold is set in `app.py` via `CONFIDENCE_THRESHOLD`
  (default `0.25`) — tune it to match how your model was validated.
- This is a demo/research tool, not a certified diagnostic device.
