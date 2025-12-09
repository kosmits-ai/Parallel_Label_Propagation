#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mpi.h>

typedef unsigned int uint;

typedef struct {
    size_t *offset;     //where each node's neighbor list starts
    uint *neighbors;    //all neighbors for all nodes
    uint *degree; //how many neighbors each node has
    uint N; //numbrer of nodes
} CSRGraph;

/* Read graph from edge list into CSR format */
CSRGraph* read_graph(const char *filename) {
    FILE *f = fopen(filename,"r");
    if(!f){ perror("fopen"); exit(1);}
    uint u,v;
    uint maxnode=0;
    size_t edge_count=0;
    while(fscanf(f,"%u %u",&u,&v)==2){
        if(u>maxnode) maxnode=u;
        if(v>maxnode) maxnode=v;
        edge_count++;
    }
    rewind(f);
    uint N = maxnode+1;
    uint *deg = calloc(N,sizeof(uint));
    while(fscanf(f,"%u %u",&u,&v)==2){
        deg[u]++; deg[v]++;
    }
    size_t *offset = malloc((N+1)*sizeof(size_t));
    offset[0]=0;
    for(uint i=0;i<N;i++) offset[i+1]=offset[i]+deg[i];
    uint *neighbors=malloc(2*edge_count*sizeof(uint));
    size_t *cur=malloc(N*sizeof(size_t));
    memcpy(cur,offset,N*sizeof(size_t));
    rewind(f);
    while(fscanf(f,"%u %u",&u,&v)==2){
        neighbors[cur[u]++] = v;
        neighbors[cur[v]++] = u;
    }
    free(cur);
    fclose(f);

    CSRGraph *g=malloc(sizeof(CSRGraph));
    g->offset=offset; g->neighbors=neighbors; g->degree=deg; g->N=N;
    return g;
}


/* Shuffle array in place */
void shuffle(uint *array, uint n){
    for(uint i=n-1;i>0;i--){
        uint j = rand() % (i+1);
        uint tmp = array[i];
        array[i] = array[j];
        array[j] = tmp;
    }
}

int main(int argc, char *argv[]){
    int size,rank;
    MPI_Init(&argc, &argv);     //initialize MPI environment.Here MPI assigns each process a unique rank ID.
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   //get rank of the process
    MPI_Comm_size(MPI_COMM_WORLD, &size);   //get total number of processes

    if(argc<2){ 
        if(rank ==0){
            fprintf(stderr,"Usage: %s <edge_list.txt> [output_file]\n",argv[0]);
        }
        MPI_Finalize();
        return 1;
    }
    const char *outfile_name = (argc>=3) ? argv[2] : NULL;
    srand(time(NULL));
    CSRGraph *g = read_graph(argv[1]);
    uint N = g->N;
    int chunk = N / size;
    int start = rank * chunk;
    int end;
    if (rank == (size - 1)){
        end = N;        //last proccess takes leftovers. If division is perfect it receives normal chunk.If we have remainder nodes, it takes them too.
    }
    else{
        end = start + chunk;
    }
    int local_n = end - start;      //number of nodes per process
    uint *label = malloc(N*sizeof(uint));   
    uint *next_label = malloc(N*sizeof(uint)); 
    for (uint i=0; i<N; i++) label[i] = i;

    uint *counts = calloc(N, sizeof(uint));
    uint *last_seen = calloc(N, sizeof(uint));
    uint *seen_list = calloc(N, sizeof(uint));
    uint iterid=1;

    uint *local_nodes = malloc(local_n * sizeof(uint));
    for (int i = 0; i < local_n; i++){
        local_nodes[i] = (uint)(start + i);   // global node indices
    }

    //Each process, reads the whole graph.Each process implemenrs the algorithm
    int *recvcounts = malloc(size * sizeof(int)); //one entry per process. Each entry indicated how many nodes each process contributes to the final array in MPI_Allgatherv
    int *displs     = malloc(size * sizeof(int));  //where to place the contribution of each process.
    for (int r = 0; r < size; r++){
        int r_start = r * chunk;
        int r_end   = (r == size - 1) ? (int)N : (r_start + chunk);
        recvcounts[r] = r_end - r_start;
        displs[r]     = r_start;
    }
    
    int global_stable = 0;
    int iter_stability;
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();
    while(!global_stable){
        int local_stable=1;
        iterid++; if(iterid==0){ memset(last_seen,0,N*sizeof(uint)); iterid=1;}

        // Shuffle node order for this iteration
        shuffle(local_nodes,local_n);

        for(uint idx=0; idx<local_n; idx++){
            uint i = local_nodes[idx];

            size_t s = g->offset[i], e = g->offset[i+1];
            if(s==e){ next_label[i]=label[i]; continue; }

            uint seen_cnt=0;
            for(size_t nbr_idx=s; nbr_idx<e; nbr_idx++){
                uint nb = g->neighbors[nbr_idx];
                uint lab = label[nb];
                if(last_seen[lab]!=iterid){
                    last_seen[lab]=iterid;
                    counts[lab]=1;
                    seen_list[seen_cnt++]=lab;
                } else counts[lab]++;
            }

            // Find max count
            uint max_count=0;
            for(uint k=0;k<seen_cnt;k++){
                if(counts[seen_list[k]]>max_count) max_count=counts[seen_list[k]];
            }

            // Pick smallest label among those with max count
            uint best_label = label[i];
            for(uint k=0;k<seen_cnt;k++){
                uint L = seen_list[k];
                if(counts[L]==max_count && L<best_label){
                    best_label = L;
                }
            }

            next_label[i] = best_label;
            if(next_label[i]!=label[i]) local_stable=0;
        }
        /*
        Each rank runs the label propagation algorithm on the nodes in its assigned range (start to end).
        Because all ranks know N, size, and the partitioning rule, every process can independently compute the recvcounts and displs arrays for all ranks.
        This allows MPI_Allgatherv to correctly reconstruct the full global label array on every process after each iteration.
        */
        MPI_Allgatherv(next_label + start, local_n, MPI_UNSIGNED, next_label, recvcounts, displs, MPI_UNSIGNED, MPI_COMM_WORLD); // It gathers different-sized chunks from all ranks into one global buffer on every process.
                                                                                                                                //  We pass next_label + start because each process updates the labels only in their specific range.Everything before and after it is garbage!
        MPI_Allreduce(&local_stable, &iter_stability, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD); //This call is like (local_stable_0) & (local_stable_1) & ..... ->if each process has local_stable=1 then iter_stability=1=global_stability so algorithm is over.
        global_stable = iter_stability;
        memcpy(label,next_label,N*sizeof(uint));
    }
    MPI_Barrier(MPI_COMM_WORLD); //wait for all processes to reach this point
    double t_end = MPI_Wtime();
    if (rank ==0){
        printf("Elapsed time: %f seconds with %d processes\n", t_end-t_start, size);
    // Write output
        FILE *fout = stdout;
        if(outfile_name){
            fout = fopen(outfile_name,"w");
            if(!fout){ perror("fopen output"); return 1; }
        }

        for(uint i=0;i<N;i++) fprintf(fout,"%u %u\n",i,label[i]);

        if(fout != stdout) fclose(fout);
    }
    // Free memory
    free(label); free(next_label);
    free(counts); free(last_seen); free(seen_list);
    free(local_nodes);
    free(recvcounts); free(displs);
    free(g->offset); free(g->neighbors); free(g->degree); free(g);



    MPI_Finalize();
    return 0;
    }

