# Oil Painting Studio

**▶ Try it in your browser: https://dasarivamsikrishna07.github.io/python_portrait/**

Drop any photo — a landscape, a portrait, a street, a pet — and watch it painted as an oil painting, stroke by
stroke, from the first broad block-in to the last highlight. Every stage is shown live, and the finished painting
can be saved as a PNG. The web version runs entirely in your browser: your photo is never uploaded.

![The finished painting in the web app](docs/preview.jpg)

## How it paints

The method follows Aaron Hertzmann's *Painterly Rendering with Curved Brush Strokes of Multiple Sizes*
(SIGGRAPH 1998), with a few additions:

1. **Read the flow.** A structure tensor, smoothed at two scales, gives every pixel the direction a brush would
   naturally travel: along a ridge, around a jaw, down a tree trunk. Where the photo is calm (sky, water, a plain
   backdrop) strokes fall back to a painter's default: near-horizontal for scenes, a diagonal hatch behind a portrait.
2. **Paint coarse to fine.** Five brushes — *Block in*, *Big shapes*, *Form*, *Detail*, *Fine detail* — each paint
   toward a copy of the photo blurred to their own size. A finer brush only starts strokes where the canvas still
   differs from the photo, so detail lands on edges and texture while flat areas stay loose and calm.
3. **Curved strokes.** Each stroke starts at the worst spot in its cell, follows the flow, and stops once the
   canvas there is already closer to the photo than its own colour.
4. **Real paint.** Wide strokes are laid as bundles of bristles, each with a different load of paint. A height map
   records how thick the paint is; at the end it is lit from the upper left like impasto, over a faint canvas weave,
   with a soft varnish sheen. The canvas starts on a warm toned ground, so any gap reads as underpainting.
5. **Faces, painted like a portrait.** When the picture has faces, each one is found with its eyes, brows, nose and
   lips (any skin tone, tilted heads included). Skin is then built up in thin, overlapping strokes that follow the
   form of the face, without the extra contrast or relief that would read as age, and a *Face and eyes* stage paints
   the features with brushes sized to the face, not to the picture. They stay visible brushstrokes, never a copy of
   the photo. The web app uses Google's [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker),
   run inside the page (the library and model are downloaded from a CDN; the photo is never sent anywhere); the
   desktop studio uses OpenCV's [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
   detector (`models/`, MIT licence), falling back to a Haar cascade.

| | |
|---|---|
| ![A painting made by the engine](docs/painting.jpg) | ![The desktop studio](docs/desktop.jpg) |
| A painting made in the web app | The desktop studio |

## Web version

`web/` is a plain static site — `index.html`, `style.css`, `app.js` and the engine port `painterly.js` — deployed
to GitHub Pages by `.github/workflows/pages.yml` on every push to `main`. To run it locally:

```bash
cd web
python -m http.server 8000
# open http://localhost:8000
```

Views: **Side by side** (the default: your photo on the left, the painting forming live on the right; on a
phone they stack), **Painting**, **Photo**, **Flow** (hue shows stroke direction) and **Compare** (move the pointer
to slide between photo and painting). **Z** zooms both pictures together, following the pointer.

Both engines (web and desktop) work the same way. Before painting, the engine gives the photo a painter's tonal push (a little local contrast and vibrance), the two
finest brushes concentrate on outlines, the paint layer gets a light sharpen, and the painting fills the photo's
rectangle exactly with clean edges. Speed 1×–8×. Pictures are painted at up to
1280 px on the long side; **Save PNG** downloads that.

## Desktop studio

`studio.py` is the same studio as a pygame window, using the Python engine `painterly.py`, with the same Side by
side default view, clean edges and tonal treatment. It adds face detection
(finer brushwork on faces) and saves at full size (long side up to 1600 px), painted again in the background.

```bash
pip install pygame Pillow numpy "opencv-python-headless<5"
python studio.py                        # empty studio: drop a photo, press O, or try the sample
python studio.py photo.jpg              # start painting straight away
python studio.py --export photo.jpg     # no window: paint at full size, save photo_painted.png
```

OpenCV 5 removed the Haar face detectors, hence the `<5` pin.

## Keyboard

| Key | Action |
|---|---|
| `O` | Open a photo (or drop one onto the window) |
| `Space` | Pause or resume |
| `R` | Paint the same photo again |
| `S` | Save the finished painting |
| `1`–`5` | Side by side, Painting, Photo, Flow, Compare |
| `Z` | Look closer (when finished) |
| `+` / `-` | Speed |
| `Tab`, `Enter` | Move between and press controls |

## Project structure

```text
python_portrait/
├── painterly.py        # painting engine (Python, NumPy + OpenCV)
├── models/             # YuNet face detector (OpenCV Zoo, MIT)
├── studio.py           # desktop studio (pygame)
├── web/
│   ├── index.html      # web studio
│   ├── style.css
│   ├── app.js          # stages, views and controls
│   ├── painterly.js    # the engine, ported to JavaScript
│   ├── faces.js        # face finder (MediaPipe Face Landmarker, in the browser)
│   └── sample.jpg      # the sample picture
├── docs/               # README images
└── .github/workflows/pages.yml
```
