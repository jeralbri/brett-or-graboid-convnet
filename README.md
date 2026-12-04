# brett-or-graboid-convnet

The motivation for this repo was to get experience vibe coding and fine-tuning an image
recognition model. Specifically, the model was constructed to tell you if an image is a
picture of my friend Brett or a picture of a Graboid from Brett's favorite movie, *Tremors*.

<table>
  <tr>
    <td align="center">
      <img src="docs/images/brett.jpeg" height="300"
           alt="Brett, a man with a shaved head and a reddish beard, sitting on a couch in a gray T-shirt and holding a green mug that reads 'Why yes, I am a fine golfer.'">
      <br><b>Brett</b>
    </td>
    <td align="center">
      <img src="docs/images/graboid.jpeg" height="300"
           alt="A Graboid from the movie Tremors: a huge brown worm-like creature with a hooked, beak-shaped head and long tentacle-like tongues, against a hazy purple sky.">
      <br><b>Graboid</b>
    </td>
  </tr>
</table>

The model can also tell if a picture is of one of my other friends: Adam, Amy, Barnyard, or
Rachel, or none of the above.

## How it works

Every image first goes to a face detector (YuNet), and that decides which of two paths it takes.
If the detector finds a face, the largest face is rotated so the eyes are level, cropped, and
passed to **FaceNet**, which converts
the face into a 512-dimension embedding. A small classification head trained on my friends'
photos picks which friend it most resembles. A verification step then checks whether the face
is actually close to that friend's training photos: if it isn't similar enough, the answer is
"unknown" instead of a name. If no face is found, the image goes to **ConvNeXt**, and the resulting embedding is
compared with the Graboid training images. Close enough means "graboid"; otherwise the answer
is "unknown". The two similarity thresholds were chosen using the validation data. The flow is the following:

```
image ─► YuNet finds a face?
           ├─ yes ─► FaceNet embedding ─► head: which friend?  + distance check: a friend at all, or "unknown"?
           └─ no  ─► ConvNeXt embedding ─► graboid, or "unknown"?
```

## Accuracy

The final system was tested once on held-out data it had never seen: 30 photos of the five
friends and Graboids, and 57 "none of the above" images (people who resemble my friends,
other movie monsters including ass-blasters and shriekers from *Tremors* and sand worms from Dune, animals, and natural scenery). It named every
known photo correctly and rejected every unknown image. With test sets this small, the honest
reading is the lower end of each 95% interval: the system is at least about 89% accurate on
friends and Graboids and rejects at least about 94% of strangers. On the validation data, it
accepted 5 of 59 unknown images, including the hardest cases: two look-alikes and three
"shriekers", another creature from *Tremors* that it mistakes for a Graboid.

Results, with intervals

| | Test result | Wilson 95% interval | Validation (for comparison) |
|---|---|---|---|
| Known: correct | **30/30** | [88.6%, 100%] | 54/54 |
| Known: wrong name | 0/30 | [0%, 11.4%] | 0/54 |
| Unknowns rejected | **57/57** | [93.7%, 100%] | 54/59 (91.5%) |
| look-alikes | 25/25 | [86.7%, 100%] | 23/25 |
| monsters | 6/6 | [61.0%, 100%] | 3/6 |
| animals and scenes | 24/24 | [86.2%, 100%] | 24/24 |

