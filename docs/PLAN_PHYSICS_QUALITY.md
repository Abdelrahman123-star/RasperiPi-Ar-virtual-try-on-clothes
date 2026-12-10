# Plan: garment quality and cheap physics

Approved in advance by the user on 2026-12-10 ("do all phases and plans and auto accept it").
No new dependencies. Everything must stay cheap enough for the Raspberry Pi 5.

## Measured problems (rendered on a test pose, 2026-12-10)
| Problem | Cause |
|---|---|
| Horizontal rings on shirts | each row's 3D depth comes from the photo's width, so edge noise becomes rings |
| Stripes on short sleeves | a fake armpit crease effect, strongest when the arms just hang |
| Dark colours look grey (black shirt 24,32,40 shown as 40,48,57) | film tone curve and a lifted black level applied on top of an already lit photo |
| Sleeves and hem look rigid | they follow the bones exactly; nothing pulls them down |
| Jeans and T-shirts move the same | one cloth setting for every garment |

## Steps
| # | Step | Files | Pass mark |
|---|---|---|---|
| 1 | Smooth the width used for depth | `reconstruct/tshirt.py` | row ripple at least halved on the 3 shirts |
| 2 | Remove sleeve stripes | `shaders/garment.frag` | no stripes in the render |
| 3 | True colours | `shaders/garment.frag` | flat colour within about 15% of the photo, folds still visible |
| 4 | Gravity: sleeve and hem hang down | `shaders/garment.vert`, `render/garment_pass.py` | raised arm: sleeve underside sags; arms down: unchanged |
| 5 | Stiffness per garment type | `render/garment_pass.py`, `garments/mesh.py` | jeans move clearly less than a T-shirt |

## Deliberately not done
- A full cloth simulation (every vertex colliding with the body). It is unlikely to fit the Pi's time budget, and
  this has not been measured. Steps 4-5 are an approximation: they look like weight, they are not simulation.
- "Arms push the fabric": the depth-based occlusion (D-056) now shows the real arm in front, which removes
  the holes this was meant to fix.

## Verification
Render before and after, timing of `render_frame`, a live run, and the quality gate. How it looks on a real
body can only be judged by the user.
