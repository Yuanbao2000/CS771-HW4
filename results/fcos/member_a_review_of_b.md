# Member B review | FCOS training loss

The training loss is ready to merge with Member A's inference implementation. The supplied patch applies to the original HW2 starter. Its final hunk adds a newline after the old inference stub and conflicts with the completed inference method. Applying the loss hunk alone to a temporary copy preserved both methods. The combined code passed a synthetic CPU forward and backward pass, an SGD update, and all four existing inference tests.

## Implementation review

- Target assignment correctly converts feature points from `(y, x)` to `(x, y)`, applies the center and level-range tests, and selects the smallest eligible ground-truth box. A synthetic case confirmed that class index zero remains foreground and that a point cannot match a box outside its pyramid level's regression range.
- The focal classification loss covers all locations. GIoU and centerness BCE use foreground locations, with box distances normalized by stride. With empty ground truth or no matching foreground points, classification remained active, regression and centerness were zero, and gradients were finite. Synthetic half-precision head tensors also produced finite losses and gradients on CPU.
- One reproducible difference from our HW2 baseline is the center-radius boundary. For an interior point exactly one center-sampling radius from the box center, Member B and the course reference include the point as foreground. Our HW2 baseline excludes it. The loss gradients confirmed the difference, so the inclusive boundary is consistent with the course reference.
