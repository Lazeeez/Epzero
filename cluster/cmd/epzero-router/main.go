// epzero-router: the Epzero cluster's coordinator and public HTTP API.
//
//	epzero-router -listen :8080 -nodes node1=10.42.1.11:7000,node2=10.42.1.12:7000,node3=10.42.1.13:7000 \
//	            -dim 512 -token-file /etc/epzero/token -state /var/lib/epzero/router.json \
//	            -origins https://epzero.dev
//
// Several routers (for availability, behind one load balancer) share the shard map through etcd
// instead of -state; one of them is elected to health-check the nodes and fail shards over:
//
//	epzero-router ... -etcd 10.42.0.5:2379,10.42.0.6:2379,10.42.0.7:2379 -cluster prod -id router-a
package main

import (
	"context"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/Lazeeez/Epzero/cluster/router"
)

func main() {
	listen := flag.String("listen", ":8080", "HTTP listen address")
	nodes := flag.String("nodes", "", "comma-separated name=host:port list of data nodes")
	shards := flag.Int("shards", 0, "number of shards (default: one per node)")
	dim := flag.Int("dim", 512, "vector dimension")
	tokenFile := flag.String("token-file", "", "file holding the bearer token for writes and chaos")
	state := flag.String("state", "router.json", "where the shard map is persisted")
	origins := flag.String("origins", "", "comma-separated CORS origins allowed to call the API")
	hedge := flag.Duration("hedge", 40*time.Millisecond, "query the other copy of a shard if the first is this slow")
	etcd := flag.String("etcd", "", "comma-separated etcd endpoints: share the shard map with other routers (replaces -state)")
	cluster := flag.String("cluster", "epzero", "with -etcd: the cluster's name (its keys are under /epzero/<name>/)")
	id := flag.String("id", "", "with -etcd: this router's name in the leader election (default: the host name)")
	lease := flag.Int("lease", 5, "with -etcd: seconds a silent leader keeps the lead before another router takes over")
	minISR := flag.Int("min-isr", 1, "in-sync replicas that must acknowledge a write (1 = refuse writes the replica doesn't have; 0 = keep accepting writes with one copy down, which can lose them)")
	strictFailover := flag.Bool("strict-failover", false, "refuse to promote a lagging replica during primary failover")
	nodeTLSCA := flag.String("node-tls-ca", "", "PEM CA certificate path for dialing epzero-node over gRPC TLS")
	nodeTLSName := flag.String("node-tls-server-name", "", "optional TLS server name override when dialing epzero-node")
	nodeAuthFile := flag.String("node-auth-token-file", "", "file holding the Bearer token for authenticating gRPC calls to epzero-node")
	fanout := flag.Int("search-fanout", 0, "concurrent shards per search (0 = all shards)")
	flag.Parse()

	log := slog.New(slog.NewTextHandler(os.Stderr, nil))
	cfg := router.Config{
		SearchFanout:      *fanout,
		Shards:            *shards,
		Dim:               *dim,
		StatePath:         *state,
		HedgeAfter:        *hedge,
		Logger:            log,
		MinInSyncReplicas: *minISR,
		StrictFailover:    *strictFailover,
	}
	if *etcd != "" {
		client, err := router.DialEtcd(strings.Split(*etcd, ","))
		if err != nil {
			log.Error("connecting to etcd", "err", err)
			os.Exit(1)
		}
		defer client.Close()
		cfg.Store = router.NewEtcdStore(client, *cluster, *lease)
		cfg.ID = *id
		if cfg.ID == "" {
			cfg.ID, _ = os.Hostname()
		}
	}
	var nodeAuth string
	if *nodeAuthFile != "" {
		data, err := os.ReadFile(*nodeAuthFile)
		if err != nil {
			log.Error("reading node auth token", "err", err)
			os.Exit(2)
		}
		nodeAuth = strings.TrimSpace(string(data))
	}
	for _, entry := range strings.Split(*nodes, ",") {
		name, addr, ok := strings.Cut(strings.TrimSpace(entry), "=")
		if !ok {
			log.Error("bad -nodes entry, want name=host:port", "entry", entry)
			os.Exit(2)
		}
		cfg.Nodes = append(cfg.Nodes, router.NodeConfig{
			Name:          name,
			Addr:          addr,
			TLSCA:         *nodeTLSCA,
			TLSServerName: *nodeTLSName,
			AuthToken:     nodeAuth,
		})
	}
	if *origins != "" {
		cfg.AllowedOrigins = strings.Split(*origins, ",")
	}
	if *tokenFile != "" {
		data, err := os.ReadFile(*tokenFile)
		if err != nil {
			log.Error("reading token", "err", err)
			os.Exit(2)
		}
		cfg.Token = strings.TrimSpace(string(data))
	}

	r, err := router.New(cfg)
	if err != nil {
		log.Error("starting router", "err", err)
		os.Exit(1)
	}
	defer r.Close()
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	r.Bootstrap(ctx)
	go r.Run(ctx)

	// Bounded timeouts so slow or idle clients can't hold connections open indefinitely; reads allow
	// time for the largest upsert body (256 MiB).
	server := &http.Server{
		Addr:              *listen,
		Handler:           r.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       2 * time.Minute,
		WriteTimeout:      2 * time.Minute,
		IdleTimeout:       2 * time.Minute,
	}
	go func() {
		<-ctx.Done()
		shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		server.Shutdown(shutdown)
	}()
	log.Info("router listening", "addr", *listen, "nodes", len(cfg.Nodes))
	if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Error("http server", "err", err)
		os.Exit(1)
	}
}
