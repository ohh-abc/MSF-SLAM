import importlib.util
from pathlib import Path
import numpy as np
import unittest
import onnx
from onnx import helper,numpy_helper

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('quantize_models',ROOT/'quantize_models.py')
quantize=importlib.util.module_from_spec(spec)
spec.loader.exec_module(quantize)



class QuantizationTests(unittest.TestCase):

    def test_letterbox_keeps_rgb_and_padding(self):
        bgr=np.zeros((2,4,3),np.uint8)
        bgr[:]=[0,128,255]
        actual=quantize.preprocess(bgr,4,4,'yolo')
        np.testing.assert_allclose(actual[0,:,0,:],114/255)
        np.testing.assert_allclose(actual[0,:,1,0],[1,128/255,0])
        assert actual.flags.c_contiguous and actual.dtype==np.float32


    def test_sam2_normalization_uses_rgb_channel_order(self):
        bgr=np.full((4,4,3),100,np.uint8)
        np.testing.assert_allclose(quantize.preprocess(bgr,4,4,'sam2')[0,:,0,0],
                                   (100-np.array([123.675,116.28,103.53]))/np.array([58.395,57.12,57.375]),atol=1e-6)


    def test_deformable_offsets_masks_and_detection_output_are_excluded(self):
        names=['/model.0/conv/Conv','/model.4/dcn/offset/Conv','/model.4/dcn/mask/Conv',
               '/model.29/dyhead.0/spatial_align/offset/Conv','/model.29/cv3.0/cv3.0.2/Conv']
        model=helper.make_model(helper.make_graph([helper.make_node('Conv',['x','weight'],[str(i)],name=name) for i,name in enumerate(names)],'layers',[],[]))
        selected,excluded=quantize.quantized_nodes(model,'yolo',[])
        assert selected==[names[0]] and excluded==names[1:]


    def test_attention_score_products_remain_float(self):
        nodes=[helper.make_node('MatMul',['x','weight'],['projection'],name='projection'),
               helper.make_node('MatMul',['query','key'],['scores'],name='attention_score')]
        weight=numpy_helper.from_array(np.ones((2,2),np.float32),name='weight')
        model=helper.make_model(helper.make_graph(nodes,'attention',[],[],[weight]))
        assert quantize.quantized_nodes(model,'sam2-encoder',[])==(['projection'],['attention_score'])


    def test_invalid_sample_count_fails_before_calibration(self):
        with unittest.TestCase().assertRaisesRegex(ValueError,'--samples'):
            quantize.select_images(['one','two'],1)

if __name__ == "__main__":
    unittest.main()
