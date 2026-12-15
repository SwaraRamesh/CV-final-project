# CV-final-project
Abstract: Scenes can be represented by a series of images or a continuous video stream, and
by tying these frames together, we can create a dynamic 3D reconstruction of any
scene. We implement a version of ARROW, which is a feed-forward model that
predicts a pixel’s 3D position at any target time and from any reference camera.
This allows users to create a multi-view, fully fledged out 4D environment from
a single video or a few images. Training on 97 synthetic PointOdyssey scenes
with GroundTruth data, our model reaches 64% relative accuracy on unseen test
scenes, while incorporating DINOv2.