import test from 'node:test'
import assert from 'node:assert/strict'
import { drawCrop, moveCrop, resizeCrop, pixelCrop, modelWindow, MIN_CROP } from '../src/utils/cropGeometry.js'

const near = (a,b) => assert.ok(Math.abs(a-b) < 1e-9, `${a} != ${b}`)
const inside = crop => {
  assert.ok(crop.x >= 0 && crop.y >= 0)
  assert.ok(crop.width >= MIN_CROP - 1e-9 && crop.height >= MIN_CROP - 1e-9)
  assert.ok(crop.x + crop.width <= 1 + 1e-9 && crop.y + crop.height <= 1 + 1e-9)
}

test('drawing works in either direction and clamps outside the image', () => {
  assert.deepEqual(drawCrop({x:.8,y:.9},{x:.2,y:.1}), drawCrop({x:.2,y:.1},{x:.8,y:.9}))
  assert.deepEqual(drawCrop({x:-1,y:-2},{x:3,y:2}), {x:0,y:0,width:1,height:1})
})
test('moving to the edge preserves the selected dimensions', () => {
  const crop={x:.2,y:.3,width:.4,height:.5}
  assert.deepEqual(moveCrop(crop,10,10), {x:.6,y:.5,width:.4,height:.5})
  assert.deepEqual(moveCrop(crop,-10,-10), {x:0,y:0,width:.4,height:.5})
  assert.deepEqual(crop,{x:.2,y:.3,width:.4,height:.5})
})
test('all handles keep the crop in bounds and prevent inverted selections', () => {
  for (const handle of ['n','s','e','w','nw','ne','sw','se']) {
    for (const dx of [-2,-.2,0,.2,2]) for (const dy of [-2,-.2,0,.2,2]) {
      inside(resizeCrop({x:.2,y:.2,width:.6,height:.6},handle,dx,dy))
    }
  }
})
test('corner resizing anchors the opposite corner', () => {
  const result=resizeCrop({x:.2,y:.2,width:.6,height:.6},'nw',.1,.1)
  near(result.x+result.width,.8);near(result.y+result.height,.8)
})
test('pixel exports remain on the original image and include its full edges', () => {
  assert.deepEqual(pixelCrop({x:0,y:0,width:1,height:1},4032,3024),{x:0,y:0,width:4032,height:3024})
  assert.deepEqual(pixelCrop({x:.25,y:.1,width:.5,height:.8},1000,500),{x:250,y:50,width:500,height:400})
  assert.deepEqual(pixelCrop({x:1,y:1,width:0,height:0},1000,500),{x:999,y:499,width:1,height:1})
})
test('model preview shows the center crop rather than the full selected rectangle', () => {
  const square=modelWindow({x:0,y:0,width:1,height:1},1000,1000)
  near(square.x,.0625);near(square.width,.875)
  const landscape=modelWindow({x:0,y:0,width:1,height:1},2000,1000)
  near(landscape.x,.28125);near(landscape.width,.4375)
  near(landscape.y,.0625);near(landscape.height,.875)
})
