fn main() {
    println!("cargo:rerun-if-changed=../../infrastructure/postgres/migrations");
}
