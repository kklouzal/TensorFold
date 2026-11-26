import pytest


@pytest.mark.parametrize(("rows", "indices"), [
    (17, []), (17, [17, 17]), (17, [17, 0, 16, 17, 16]), (1024, [1023, 1024, 42]),
])
def test_prompt_gather_copies_exact_bits_and_zeroes_sentinel(rows, indices):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires the actual SM70 gather")

    from tensorfold.families.gemma4.sm70.prompt_gather import gather_prompt_rows

    width = 2816
    # All bit patterns are intentional, including FP16 NaN payloads and signed zero.
    source = torch.arange(rows * width, dtype=torch.int32, device="cuda").to(torch.int16).view(rows, width)
    source[0, :2] = torch.tensor([-32768, 0x7E01], dtype=torch.int16, device="cuda")
    index = torch.tensor(indices, dtype=torch.int64, device="cuda")
    expected = torch.cat((source, source.new_zeros((1, width)))).index_select(0, index)
    result = gather_prompt_rows(source.view(torch.float16), index)
    assert result.dtype == torch.float16 and result.is_contiguous()
    assert torch.equal(result.view(torch.int16), expected)
