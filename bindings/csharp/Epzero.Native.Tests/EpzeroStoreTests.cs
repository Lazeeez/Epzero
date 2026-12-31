using Epzero.Native;
using Xunit;

namespace Epzero.Native.Tests;

public class EpzeroStoreTests
{
    [Fact]
    public void RoundtripBatchUpsertHybridSearchAndPersistence()
    {
        Assert.Equal(1u, EpzeroRuntime.CApiVersion());
        Assert.False(string.IsNullOrWhiteSpace(EpzeroRuntime.Version()));

        var dir = Path.Combine(Path.GetTempPath(), $"epzero_cs_test_{Guid.NewGuid():N}");
        try
        {
            using (var store = EpzeroStore.Open(dir, dim: 4, EpzeroMetric.Cosine, syncMode: EpzeroSyncMode.Always, enableText: true))
            {
                store.UpsertBatch(
                    labels: [1, 2, 3],
                    vectors: [1f, 0f, 0f, 0f, 0.95f, 0.31225f, 0f, 0f, 0f, 0f, 1f, 0f],
                    texts: ["checkout error E-1042", "refund policy guide", "tokyo cluster deploy"],
                    metadatasJson: ["{\"lang\":\"en\"}", "{\"lang\":\"en\"}", "{\"lang\":\"ja\"}"]);

                Assert.Equal(3, store.Count);
                Assert.Equal("{\"lang\":\"en\"}", store.GetMetadataJson(1));

                var hybrid = store.SearchHybrid([0.95f, 0.31225f, 0f, 0f], "E-1042", k: 2, ef: 32, vecWeight: 1.0, textWeight: 2.5);
                Assert.Equal(1ul, hybrid[0].Label);

                var health = store.HealthJson();
                Assert.Contains("\"live\":3", health);
                store.Flush();
            }

            using (var reopened = EpzeroStore.Open(dir, dim: 4, EpzeroMetric.Cosine, syncMode: EpzeroSyncMode.Batch, enableText: true))
            {
                Assert.Equal(3, reopened.Count);
                reopened.Remove(3);
                reopened.Compact();
                Assert.Equal(2, reopened.Count);
            }
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }
}
