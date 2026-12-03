# The example of Fig 8

Frame F031, `bare` skeleton. The values of `which` (position 2) and `who` (position 5) are swapped for the words after them.

|  | Sentence | Equals the traded target |
|---|---|---|
| Head-initial input | cat which drags snake who observes fox vanishes |  |
| Original translation | fox observes who snake drags which cat vanishes |  |
| Traded target | snake drags who fox observes which cat vanishes |  |
| Output under the swap, position offset 0 | snake drags who snake observes which cat vanishes | no |
| Output under the swap, position offset 1 | snake drags who fox observes which cat vanishes | yes |
| Output under the swap, position offset 10 | snake drags who fox observes which cat vanishes | yes |
| Output under the swap, position offset 37 | snake drags who fox observes which cat vanishes | yes |
| Output under the swap, position offset 80 | snake drags who fox observes which cat vanishes | yes |
